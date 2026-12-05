// Directory of KV-tier objects. Each object is one file under obj/, written to a
// temporary name and renamed, so a reader never sees a short file. put and get
// run on a single worker thread; poll never blocks and forgets a finished ticket.
#include "family/impl/kv_tier/file_store.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sinfer::family::detail {
namespace {

constexpr char kMagic[4] = {'S', 'G', 'K', '1'};

[[nodiscard]] std::string hex_key(const kvtier::Key& key) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        out[static_cast<std::size_t>(i * 2)]     = kHex[key.bytes[static_cast<std::size_t>(i)] >> 4];
        out[static_cast<std::size_t>(i * 2 + 1)] = kHex[key.bytes[static_cast<std::size_t>(i)] & 0x0f];
    }
    return out;
}

[[nodiscard]] std::filesystem::path object_path(const std::filesystem::path& root, const kvtier::Key& key) {
    return root / "obj" / hex_key(key);
}

void write_header(std::ostream& out, const kvtier::ObjectRef& object) {
    char header[24] = {};
    std::memcpy(header, kMagic, 4);
    header[4] = static_cast<char>(static_cast<std::uint8_t>(object.kind));
    const auto store_u32 = [](char* dest, std::uint32_t value) {
        for (int i = 0; i < 4; ++i) { dest[i] = static_cast<char>(static_cast<std::uint8_t>(value >> (8 * i))); }
    };
    const auto store_u64 = [](char* dest, std::uint64_t value) {
        for (int i = 0; i < 8; ++i) { dest[i] = static_cast<char>(static_cast<std::uint8_t>(value >> (8 * i))); }
    };
    store_u32(header + 8, object.first_token);
    store_u32(header + 12, object.tokens);
    store_u64(header + 16, object.bytes);
    out.write(header, sizeof(header));
}

[[nodiscard]] bool read_header(std::istream& in, kvtier::ObjectRef& object) {
    char header[24];
    in.read(header, sizeof(header));
    if (!in || std::memcmp(header, kMagic, 4) != 0) { return false; }
    const auto load_u32 = [](const char* src) {
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) { value |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(src[i])) << (8 * i); }
        return value;
    };
    const auto load_u64 = [](const char* src) {
        std::uint64_t value = 0;
        for (int i = 0; i < 8; ++i) { value |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(src[i])) << (8 * i); }
        return value;
    };
    object.kind        = static_cast<kvtier::Kind>(static_cast<std::uint8_t>(header[4]));
    object.first_token = load_u32(header + 8);
    object.tokens      = load_u32(header + 12);
    object.bytes       = load_u64(header + 16);
    return true;
}

[[nodiscard]] bool write_object(const std::filesystem::path& path, const kvtier::ObjectRef& object,
                                const kvtier::Span& span) {
    if (span.data == nullptr && object.bytes != 0) { return false; }
    if (span.bytes < object.bytes) { return false; }
    const auto temporary = path.string() + ".partial";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) { return false; }
        write_header(out, object);
        if (object.bytes != 0) { out.write(static_cast<const char*>(span.data), static_cast<std::streamsize>(object.bytes)); }
        out.flush();
        if (!out) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            return false;
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        return false;
    }
    return true;
}

[[nodiscard]] bool read_object(const std::filesystem::path& path, const kvtier::ObjectRef& wanted, const kvtier::Span& span) {
    if (span.data == nullptr || span.bytes < wanted.bytes) { return false; }
    std::ifstream in(path, std::ios::binary);
    if (!in) { return false; }
    kvtier::ObjectRef stored;
    stored.key = wanted.key;
    if (!read_header(in, stored) || stored.bytes != wanted.bytes) { return false; }
    if (wanted.bytes != 0) {
        in.read(static_cast<char*>(span.data), static_cast<std::streamsize>(wanted.bytes));
        if (!in) { return false; }
    }
    return true;
}

} // namespace

struct FileKvStore::Worker {
    struct Job {
        kvtier::Ticket id = 0;
        bool is_put       = false;
        std::vector<kvtier::ObjectRef> objects;
        std::vector<kvtier::Span> spans;
    };

    explicit Worker(std::filesystem::path root) : root(std::move(root)) {
        thread = std::thread([this] { run(); });
    }

    ~Worker() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        cv.notify_all();
        if (thread.joinable()) { thread.join(); }
    }

    [[nodiscard]] kvtier::Ticket enqueue(Job job) {
        std::lock_guard lock(mutex);
        job.id = next_ticket++;
        if (job.id == 0) { job.id = next_ticket++; }
        const kvtier::Ticket id = job.id;
        queue.push_back(std::move(job));
        cv.notify_one();
        return id;
    }

    [[nodiscard]] int poll(kvtier::Ticket ticket) {
        std::lock_guard lock(mutex);
        if (const auto it = results.find(ticket); it != results.end()) {
            const int status = it->second;
            results.erase(it);
            return status;
        }
        if (running == ticket) { return SINFER_KVTIER_PENDING; }
        for (const Job& job : queue) {
            if (job.id == ticket) { return SINFER_KVTIER_PENDING; }
        }
        return SINFER_KVTIER_FAILED;
    }

    void erase(std::span<const kvtier::Key> keys) {
        std::vector<kvtier::ObjectRef> removed;
        for (const kvtier::Key& key : keys) {
            const auto path = object_path(root, key);
            std::ifstream in(path, std::ios::binary);
            kvtier::ObjectRef object;
            object.key = key;
            if (!in || !read_header(in, object)) { continue; }
            in.close();
            std::error_code error;
            std::filesystem::remove(path, error);
            if (!error) { removed.push_back(object); }
        }
        kvtier::Listener listener;
        {
            std::lock_guard lock(mutex);
            listener = this->listener;
        }
        if (listener && !removed.empty()) { listener(removed, false); }
    }

    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mutex);
                cv.wait(lock, [&] { return stop || !queue.empty(); });
                if (queue.empty()) { return; }
                job     = std::move(queue.front());
                queue.pop_front();
                running = job.id;
            }
            int status = SINFER_KVTIER_DONE;
            try {
                if (job.is_put) {
                    if (job.objects.size() != job.spans.size()) { status = SINFER_KVTIER_FAILED; }
                    for (std::size_t i = 0; status == SINFER_KVTIER_DONE && i < job.objects.size(); ++i) {
                        if (!write_object(object_path(root, job.objects[i].key), job.objects[i], job.spans[i])) {
                            status = SINFER_KVTIER_FAILED;
                        }
                    }
                } else {
                    if (job.objects.size() != job.spans.size()) { status = SINFER_KVTIER_FAILED; }
                    for (std::size_t i = 0; status == SINFER_KVTIER_DONE && i < job.objects.size(); ++i) {
                        if (!read_object(object_path(root, job.objects[i].key), job.objects[i], job.spans[i])) {
                            status = SINFER_KVTIER_FAILED;
                        }
                    }
                }
            } catch (...) {
                status = SINFER_KVTIER_FAILED;
            }
            kvtier::Listener listener;
            {
                std::lock_guard lock(mutex);
                listener = this->listener;
            }
            if (status == SINFER_KVTIER_DONE && listener) {
                try {
                    listener(job.objects, job.is_put);
                } catch (...) {
                    status = SINFER_KVTIER_FAILED;
                }
            }
            {
                std::lock_guard lock(mutex);
                results[job.id] = status;
                if (running == job.id) { running = 0; }
            }
        }
    }

    std::filesystem::path root;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> queue;
    std::unordered_map<kvtier::Ticket, int> results;
    kvtier::Ticket next_ticket = 1;
    kvtier::Ticket running     = 0;
    bool stop                  = false;
    kvtier::Listener listener;
    std::thread thread;
};

FileKvStore::FileKvStore(std::string root) : root_(std::move(root)) {
    if (root_.empty()) { throw std::invalid_argument("file KV store needs a directory"); }
    std::filesystem::create_directories(std::filesystem::path(root_) / "obj");
    worker_ = std::make_unique<Worker>(std::filesystem::path(root_));
}

FileKvStore::~FileKvStore() = default;

void FileKvStore::remove_tree(const std::string& path) noexcept {
    if (path.empty()) { return; }
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

kvtier::Caps FileKvStore::caps() const {
    return kvtier::Caps{.persistent           = 1,
                        .cross_process        = 1,
                        .zero_copy_registered = 0,
                        .async                = 1,
                        .chunk_tokens         = kvtier::kChunkTokens};
}

bool FileKvStore::register_host(void*, std::size_t) { return true; }

void FileKvStore::contains(std::span<const kvtier::ObjectRef> objects, std::span<std::uint8_t> present) {
    const std::filesystem::path root(root_);
    for (std::size_t i = 0; i < objects.size() && i < present.size(); ++i) {
        present[i] = 0;
        std::ifstream in(object_path(root, objects[i].key), std::ios::binary);
        kvtier::ObjectRef stored;
        if (!in || !read_header(in, stored)) { continue; }
        present[i] = stored.bytes == objects[i].bytes ? 1 : 0;
    }
}

kvtier::Ticket FileKvStore::put(std::span<const kvtier::ObjectRef> objects, std::span<const kvtier::Span> spans) {
    if (objects.size() != spans.size()) { throw std::invalid_argument("kvtier put needs one span per object"); }
    Worker::Job job;
    job.is_put = true;
    job.objects.assign(objects.begin(), objects.end());
    job.spans.assign(spans.begin(), spans.end());
    return worker_->enqueue(std::move(job));
}

kvtier::Ticket FileKvStore::get(std::span<const kvtier::ObjectRef> objects, std::span<const kvtier::Span> spans) {
    if (objects.size() != spans.size()) { throw std::invalid_argument("kvtier get needs one span per object"); }
    Worker::Job job;
    job.is_put = false;
    job.objects.assign(objects.begin(), objects.end());
    job.spans.assign(spans.begin(), spans.end());
    return worker_->enqueue(std::move(job));
}

int FileKvStore::poll(kvtier::Ticket ticket) { return worker_->poll(ticket); }

void FileKvStore::erase(std::span<const kvtier::Key> keys) { worker_->erase(keys); }

void FileKvStore::set_listener(kvtier::Listener listener) {
    std::lock_guard lock(worker_->mutex);
    worker_->listener = std::move(listener);
}

namespace {
FileKvStore* as_store(void* ctx) { return static_cast<FileKvStore*>(ctx); }

std::vector<kvtier::ObjectRef> refs_of(const sinfer_kvtier_object* objects, std::size_t count) {
    std::vector<kvtier::ObjectRef> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) { out.push_back(kvtier::from_c(objects[i])); }
    return out;
}
} // namespace

sinfer_kvtier_v1 file_store_c_table(FileKvStore* store) {
    sinfer_kvtier_v1 table{};
    table.abi_version = SINFER_KVTIER_ABI_VERSION;
    table.ctx         = store;
    table.caps        = [](void* ctx) { return as_store(ctx)->caps(); };
    table.register_host = [](void* ctx, void* base, std::size_t bytes) {
        return as_store(ctx)->register_host(base, bytes) ? 0 : -1;
    };
    table.contains = [](void* ctx, const sinfer_kvtier_object* objects, std::size_t count, std::uint8_t* present) {
        const auto refs = refs_of(objects, count);
        as_store(ctx)->contains(refs, std::span<std::uint8_t>(present, count));
    };
    table.put = [](void* ctx, const sinfer_kvtier_object* objects, const sinfer_kvtier_span* spans, std::size_t count) {
        const auto refs = refs_of(objects, count);
        return as_store(ctx)->put(refs, std::span<const kvtier::Span>(spans, count));
    };
    table.get = [](void* ctx, const sinfer_kvtier_object* objects, const sinfer_kvtier_span* spans, std::size_t count) {
        const auto refs = refs_of(objects, count);
        return as_store(ctx)->get(refs, std::span<const kvtier::Span>(spans, count));
    };
    table.poll  = [](void* ctx, std::uint64_t ticket) { return as_store(ctx)->poll(ticket); };
    table.erase = [](void* ctx, const sinfer_kvtier_key* keys, std::size_t count) {
        std::vector<kvtier::Key> out(count);
        for (std::size_t i = 0; i < count; ++i) { std::memcpy(out[i].bytes.data(), keys[i].bytes, 16); }
        as_store(ctx)->erase(out);
    };
    table.set_listener = [](void* ctx, void (*callback)(void*, const sinfer_kvtier_object*, std::size_t, int),
                            void* listener_ctx) {
        if (callback == nullptr) {
            as_store(ctx)->set_listener({});
            return;
        }
        as_store(ctx)->set_listener([callback, listener_ctx](std::span<const kvtier::ObjectRef> refs, bool stored) {
            std::vector<sinfer_kvtier_object> objects;
            objects.reserve(refs.size());
            for (const auto& ref : refs) { objects.push_back(kvtier::to_c(ref)); }
            callback(listener_ctx, objects.data(), objects.size(), stored ? 1 : 0);
        });
    };
    table.close = [](void*) {};
    return table;
}

} // namespace sinfer::family::detail
