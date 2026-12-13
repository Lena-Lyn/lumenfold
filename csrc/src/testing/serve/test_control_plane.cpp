// Control plane contract and integration tests: deterministic (priority DESC, arrival_seq ASC)
// ordering, OpenAI priority/session_id parsing, tier refcount isolation, and real-engine HTTP
// lifecycle control (telemetry, park host/disk, preempt, thaw, evict, cancel).
//
// CPU unit tests always run. When LUMENFOLD_CONTROL_PLANE_TEST_ARTIFACT (or fallback
// LUMENFOLD_HOST_KV_TEST_ARTIFACT) points to a model checkpoint, the full GPU + HTTP integration
// suite executes against a live GenerationService + HttpServer.

#include "family/impl/kv_tier/file_store.h"
#include "runtime/engine/control_plane.h"
#include "serve/http_server.h"
#include "serve/openai_schema.h"
#include "serve/request.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace sinfer;
using namespace sinfer::serve;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Json  = nlohmann::json;

namespace {

int unused_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    assert(getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    close(fd);
    return ntohs(addr.sin_port);
}

template <class Pred>
void wait_until(Pred&& pred, std::chrono::milliseconds timeout = 10000ms) {
    const auto deadline = Clock::now() + timeout;
    while (!pred() && Clock::now() < deadline) { std::this_thread::sleep_for(5ms); }
    assert(pred());
}

void test_priority_comparator() {
    using sinfer::runtime::control::PriorityArrivalKey;
    using sinfer::runtime::control::priority_arrival_before;

    std::vector<PriorityArrivalKey> items = {
        {0, 1}, {10, 5}, {0, 2}, {-3, 3}, {10, 4},
    };
    std::sort(items.begin(), items.end(), priority_arrival_before);
    assert(items[0].priority == 10 && items[0].arrival_seq == 4);
    assert(items[1].priority == 10 && items[1].arrival_seq == 5);
    assert(items[2].priority == 0 && items[2].arrival_seq == 1);
    assert(items[3].priority == 0 && items[3].arrival_seq == 2);
    assert(items[4].priority == -3 && items[4].arrival_seq == 3);
}

void test_scoped_submit_control() {
    using sinfer::runtime::control::ScopedSubmitControl;
    assert(ScopedSubmitControl::current() == nullptr);
    {
        ScopedSubmitControl outer({7, "outer-sess"});
        assert(ScopedSubmitControl::current() != nullptr);
        assert(ScopedSubmitControl::current()->priority == 7);
        assert(ScopedSubmitControl::current()->session_id == "outer-sess");
        {
            ScopedSubmitControl inner({-2, "inner-sess"});
            assert(ScopedSubmitControl::current()->priority == -2);
            assert(ScopedSubmitControl::current()->session_id == "inner-sess");
        }
        assert(ScopedSubmitControl::current()->priority == 7);
        assert(ScopedSubmitControl::current()->session_id == "outer-sess");
    }
    assert(ScopedSubmitControl::current() == nullptr);
}

template <class Fn>
bool throws_api_400(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const ApiException& e) {
        return e.error().status == 400;
    }
}

void test_openai_control_parsing() {
    RequestLimits limits;
    limits.default_max_tokens = 128;

    {
        const nlohmann::ordered_json body = {
            {"model", "m"},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"priority", 25},
            {"session_id", "agent:sess_01.turn"},
        };
        const GenerationRequest req = parse_chat_completion_request(body, limits);
        assert(req.priority == 25);
        assert(req.session_id == "agent:sess_01.turn");
    }

    {
        const nlohmann::ordered_json tok_body = {
            {"model", "m"},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"tokens", {1, 2, 3, 4}},
            {"priority", -10},
            {"session_id", "tok-session"},
        };
        const GenerationRequest req = parse_chat_completion_request(tok_body, limits);
        assert(req.priority == -10);
        assert(req.session_id == "tok-session");
        assert(req.prompt_token_ids.size() == 4);
    }

    {
        const nlohmann::ordered_json comp_body = {
            {"model", "m"},
            {"prompt", "hello"},
            {"priority", 3},
            {"session_id", "comp-1"},
        };
        const GenerationRequest req = parse_completion_request(comp_body, limits);
        assert(req.priority == 3);
        assert(req.session_id == "comp-1");
    }

    {
        const nlohmann::ordered_json null_body = {
            {"model", "m"},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"priority", nullptr},
            {"session_id", nullptr},
        };
        const GenerationRequest req = parse_chat_completion_request(null_body, limits);
        assert(req.priority == 0);
        assert(req.session_id.empty());
    }

    assert(throws_api_400([&] {
        parse_chat_completion_request(
            {{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"priority", "fast"}},
            limits);
    }));
    assert(throws_api_400([&] {
        parse_chat_completion_request(
            {{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"priority", 99999999999LL}},
            limits);
    }));
    assert(throws_api_400([&] {
        parse_chat_completion_request(
            {{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"session_id", ""}},
            limits);
    }));
    assert(throws_api_400([&] {
        parse_chat_completion_request(
            {{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"session_id", "bad/slash"}},
            limits);
    }));
    assert(throws_api_400([&] {
        parse_chat_completion_request(
            {{"model", "m"},
             {"messages", {{{"role", "user"}, {"content", "hi"}}}},
             {"session_id", std::string(129, 'a')}},
            limits);
    }));
}

void test_file_kv_store_shared_chunk_erase() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() /
                     ("lumenfold_cp_filestore_" + std::to_string(getpid()));
    fs::remove_all(dir);
    {
        sinfer::family::detail::FileKvStore store(dir, 32ULL << 20);
        std::vector<std::byte> buf(4096, std::byte{0x2A});

        sinfer::kvtier::ObjectRef shared_chunk{};
        shared_chunk.key.bytes[0] = 0x10;
        shared_chunk.kind         = sinfer::kvtier::Kind::Chunk;
        shared_chunk.bytes        = buf.size();

        sinfer::kvtier::ObjectRef bound_a{};
        bound_a.key.bytes[0] = 0x20;
        bound_a.kind         = sinfer::kvtier::Kind::Boundary;
        bound_a.bytes        = buf.size();

        sinfer::kvtier::ObjectRef bound_b{};
        bound_b.key.bytes[0] = 0x30;
        bound_b.kind         = sinfer::kvtier::Kind::Boundary;
        bound_b.bytes        = buf.size();

        const std::vector<sinfer::kvtier::ObjectRef> refs = {shared_chunk, bound_a, bound_b};
        const std::vector<sinfer::kvtier::Span> spans = {
            {buf.data(), buf.size()}, {buf.data(), buf.size()}, {buf.data(), buf.size()}};
        const auto ticket = store.put(refs, spans);
        int st            = SINFER_KVTIER_PENDING;
        while ((st = store.poll(ticket)) == SINFER_KVTIER_PENDING) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        assert(st == SINFER_KVTIER_DONE);
        assert(store.entry_count() == 3);
        const std::size_t before = store.used_bytes();
        assert(before >= 3 * buf.size());

        // Erasing only unshared bound_a leaves shared_chunk and bound_b intact.
        const sinfer::kvtier::Key erase_a[] = {bound_a.key};
        store.erase(erase_a);
        std::uint8_t present[3]{};
        store.contains(refs, present);
        assert(present[0] == 1 && present[1] == 0 && present[2] == 1);
        assert(store.entry_count() == 2);
        assert(store.used_bytes() < before);
    }
    fs::remove_all(dir);
}

void run_http_integration_tests(const char* artifact_path) {
    namespace fs = std::filesystem;
    const auto disk_dir = fs::temp_directory_path() /
                          ("lumenfold_cp_http_disk_" + std::to_string(getpid()));
    fs::remove_all(disk_dir);
    fs::create_directories(disk_dir);

    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{disk_dir};

    ServeOptions options;
    options.artifact_path          = artifact_path;
    options.model_id_override      = "cp-test";
    options.api_key                = "cp-secret";
    options.port                   = unused_port();
    options.max_context            = 1024;
    options.kv_capacity            = KvCapacityPolicy::explicit_capacity(1024);
    options.max_concurrency        = 1;
    options.max_pending_requests   = 256;
    options.control_port           = unused_port();
    options.pending_timeout_ms     = 10000;
    options.prefix_cache_host_bytes = 1ULL << 30;
    options.prefix_cache_disk_bytes = 2ULL << 30;
    options.prefix_cache_disk_dir  = disk_dir.string();
    options.use_cuda_graph         = false;
    options.log_stats_interval_ms  = 0;

    GenerationService service(options);
    service.warmup();
    HttpServer server(options);
    assert(server.bind());
    server.attach(service);
    auto listener = std::async(std::launch::async, [&] { return server.listen(); });
    wait_until([&] { return server.is_running(); });

    struct ServerStop {
        HttpServer& srv;
        std::future<bool>& fut;
        ~ServerStop() {
            srv.stop();
            (void)fut.get();
        }
    } stopper{server, listener};

    auto make_client = [&] {
        auto cli = std::make_unique<httplib::Client>("127.0.0.1", options.port);
        cli->set_read_timeout(30, 0);
        return cli;
    };
    auto make_control_client = [&] {
        auto cli = std::make_unique<httplib::Client>("127.0.0.1", options.control_port);
        cli->set_read_timeout(30, 0);
        cli->set_keep_alive(true);
        return cli;
    };
    const httplib::Headers auth = {{"Authorization", "Bearer cp-secret"}};

    auto client         = make_client();
    auto control_client = make_control_client();

    // 1. Auth enforcement on /v1/control/* & isolated control port surface
    {
        auto res = client->Get("/v1/control/telemetry");
        assert(res && res->status == 401);
        auto cres_unauth = control_client->Get("/v1/control/telemetry");
        assert(cres_unauth && cres_unauth->status == 401);
        auto chealth = control_client->Get("/health");
        assert(chealth && chealth->status == 200);
        auto cinfer = control_client->Post("/v1/chat/completions", auth, "{}", "application/json");
        assert(cinfer && cinfer->status == 404);
    }

    // 2. Telemetry schema baseline
    {
        auto res = client->Get("/v1/control/telemetry", auth);
        assert(res && res->status == 200);
        const Json tel = Json::parse(res->body);
        assert(tel.at("kv_capacity_tokens").get<std::uint64_t>() >= 1024);
        assert(tel.at("kv_used_tokens").get<std::uint64_t>() == 0);
        assert(tel.at("kv_free_tokens").get<std::uint64_t>() ==
               tel.at("kv_capacity_tokens").get<std::uint64_t>());
        assert(tel.at("kv_page_size").get<std::uint32_t>() == 64);
        assert(tel.at("vram_total_bytes").get<std::uint64_t>() > 0);
        assert(tel.at("host_enabled").get<bool>());
        assert(tel.at("host_capacity_bytes").get<std::uint64_t>() > 0);
        assert(tel.at("host_used_bytes").get<std::uint64_t>() == 0);
        assert(tel.at("disk_enabled").get<bool>());
        assert(tel.at("disk_capacity_bytes").get<std::uint64_t>() > 0);
        assert(tel.at("disk_used_bytes").get<std::uint64_t>() == 0);
        assert(tel.at("max_num_seqs").get<std::uint32_t>() == 1);
        assert(tel.at("active_lanes").get<std::uint32_t>() == 0);
        assert(tel.at("queued_requests").get<std::uint32_t>() == 0);
        assert(tel.at("max_model_len").get<std::uint64_t>() == 1024);
        assert(tel.contains("yarn_enabled") && tel.at("yarn_enabled").is_boolean());
        assert(tel.contains("rope_scaling_factor") && tel.at("rope_scaling_factor").is_number());
        assert(tel.contains("max_num_seqs_auto") && tel.at("max_num_seqs_auto").is_boolean());
        assert(tel.contains("virtual_slot_capacity") &&
               tel.at("virtual_slot_capacity").is_number_unsigned());
        assert(tel.contains("mapped_slot_vram_bytes") &&
               tel.at("mapped_slot_vram_bytes").is_number_unsigned());
    }

    // 3. Turn 1 in VRAM -> park(host) -> park(disk) -> thaw(host) -> thaw(vram) -> evict(all)
    const Json turn1 = {
        {"model", "cp-test"},
        {"session_id", "sess-a"},
        {"priority", 5},
        {"messages", {{{"role", "user"}, {"content", "Reply with one word: hello"}}}},
        {"max_tokens", 8},
        {"temperature", 0.0},
    };
    std::string reply1 = "hello";
    {
        auto res = client->Post("/v1/chat/completions", auth, turn1.dump(), "application/json");
        assert(res && res->status == 200);
        const Json body = Json::parse(res->body);
        if (body.contains("choices") && !body.at("choices").empty() &&
            body.at("choices").at(0).at("message").contains("content") &&
            body.at("choices").at(0).at("message").at("content").is_string()) {
            const std::string text = body.at("choices").at(0).at("message").at("content").get<std::string>();
            if (!text.empty()) { reply1 = text; }
        }
    }

    {
        auto sres = client->Get("/v1/control/sessions", auth);
        assert(sres && sres->status == 200);
        const Json sessions = Json::parse(sres->body).at("sessions");
        assert(sessions.size() == 1);
        const auto& s = sessions.at(0);
        assert(s.at("session_id") == "sess-a");
        assert(s.at("state") == "retained_vram");
        assert(s.at("vram_bytes").get<std::uint64_t>() > 0);
        assert(s.at("token_count").get<std::uint32_t>() > 0);
        assert(s.at("priority").get<std::int32_t>() == 5);
        assert(s.at("active_request_id").is_null());

        auto tres = client->Get("/v1/control/telemetry", auth);
        const Json tel = Json::parse(tres->body);
        assert(tel.at("kv_used_tokens").get<std::uint64_t>() > 0);
    }

    // Park VRAM -> Host DDR5 (VRAM must drop immediately to 0; disk unchanged at 0)
    {
        auto pres = client->Post("/v1/control/sessions/sess-a/park", auth,
                                 Json{{"target", "host"}}.dump(), "application/json");
        assert(pres && pres->status == 200);
        const Json parked = Json::parse(pres->body);
        assert(parked.at("state") == "parked_host");
        assert(parked.at("vram_bytes").get<std::uint64_t>() == 0);
        assert(parked.at("host_bytes").get<std::uint64_t>() > 0);
        assert(parked.at("disk_bytes").get<std::uint64_t>() == 0);

        const Json tel = Json::parse(client->Get("/v1/control/telemetry", auth)->body);
        assert(tel.at("kv_used_tokens").get<std::uint64_t>() == 0);
        assert(tel.at("host_entries").get<std::uint64_t>() >= 1);
        assert(tel.at("host_used_bytes").get<std::uint64_t>() > 0);
        assert(tel.at("host_offloads").get<std::uint64_t>() >= 1);
        assert(tel.at("disk_used_bytes").get<std::uint64_t>() == 0);
    }

    // Park Host -> Disk NVMe (host_used_bytes drops to 0, disk_used_bytes > 0)
    {
        auto pres = client->Post("/v1/control/sessions/sess-a/park", auth,
                                 Json{{"target", "disk"}}.dump(), "application/json");
        assert(pres && pres->status == 200);
        const Json parked = Json::parse(pres->body);
        assert(parked.at("state") == "parked_disk");
        assert(parked.at("vram_bytes").get<std::uint64_t>() == 0);
        assert(parked.at("host_bytes").get<std::uint64_t>() == 0);
        assert(parked.at("disk_bytes").get<std::uint64_t>() > 0);

        const Json tel = Json::parse(client->Get("/v1/control/telemetry", auth)->body);
        assert(tel.at("kv_used_tokens").get<std::uint64_t>() == 0);
        assert(tel.at("host_used_bytes").get<std::uint64_t>() == 0);
        assert(tel.at("disk_used_bytes").get<std::uint64_t>() > 0);
        assert(tel.at("disk_entries").get<std::uint64_t>() >= 1);
        assert(tel.at("disk_spills").get<std::uint64_t>() >= 1);
    }

    // Thaw Disk -> Host DDR5 -> VRAM
    {
        auto thost = client->Post("/v1/control/sessions/sess-a/thaw", auth,
                                  Json{{"target", "host"}}.dump(), "application/json");
        assert(thost && thost->status == 200);
        const Json thawed = Json::parse(thost->body);
        assert(thawed.at("state") == "parked_host");
        assert(thawed.at("host_bytes").get<std::uint64_t>() > 0);

        auto tvram = client->Post("/v1/control/sessions/sess-a/thaw", auth,
                                  Json{{"target", "vram"}}.dump(), "application/json");
        assert(tvram && tvram->status == 200);
        const Json vram_s = Json::parse(tvram->body);
        assert(vram_s.at("state") == "retained_vram");
        assert(vram_s.at("vram_bytes").get<std::uint64_t>() > 0);

        const Json tel = Json::parse(client->Get("/v1/control/telemetry", auth)->body);
        assert(tel.at("kv_used_tokens").get<std::uint64_t>() > 0);
        assert(tel.at("disk_restores").get<std::uint64_t>() >= 1);
        assert(tel.at("host_restores").get<std::uint64_t>() >= 1);
    }

    // Turn 2 via X-Session-Id header then DELETE /v1/control/sessions/sess-a
    {
        httplib::Headers hdr = auth;
        hdr.emplace("X-Session-Id", "sess-a");
        const Json turn2 = {
            {"model", "cp-test"},
            {"messages",
             {{{"role", "user"}, {"content", "Reply with one word: hello"}},
              {{"role", "assistant"}, {"content", reply1}},
              {{"role", "user"}, {"content", "And goodbye?"}}}},
            {"max_tokens", 4},
            {"temperature", 0.0},
        };
        auto res = client->Post("/v1/chat/completions", hdr, turn2.dump(), "application/json");
        assert(res && res->status == 200);

        auto del = client->Delete("/v1/control/sessions/sess-a", auth);
        assert(del && del->status == 200);
        const Json del_json = Json::parse(del->body);
        assert(del_json.at("deleted").get<bool>());

        const Json tel = Json::parse(client->Get("/v1/control/telemetry", auth)->body);
        assert(tel.at("kv_used_tokens").get<std::uint64_t>() == 0);
        assert(tel.at("host_used_bytes").get<std::uint64_t>() == 0);
        assert(tel.at("disk_used_bytes").get<std::uint64_t>() == 0);
        assert(tel.at("disk_entries").get<std::uint64_t>() == 0);
        assert(Json::parse(client->Get("/v1/control/sessions", auth)->body).at("sessions").empty());
    }

    // 4. Priority queue ordering + reprioritization + preempt park + cancel
    std::vector<std::string> completion_order;
    std::mutex order_mu;

    auto blocker_fut = std::async(std::launch::async, [&] {
        auto c = make_client();
        const Json req = {
            {"model", "cp-test"},
            {"session_id", "blocker"},
            {"priority", 0},
            {"messages", {{{"role", "user"}, {"content", "Count slowly: one, two, three"}}}},
            {"max_tokens", 400},
            {"ignore_eos", true},
            {"temperature", 0.0},
        };
        return c->Post("/v1/chat/completions", auth, req.dump(), "application/json");
    });

    std::uint64_t blocker_req_id = 0;
    wait_until([&] {
        auto r = client->Get("/v1/control/requests", auth);
        if (!r || r->status != 200) { return false; }
        const Json list = Json::parse(r->body).at("requests");
        for (const auto& item : list) {
            if (item.at("session_id") == "blocker" && item.at("state") == "running") {
                blocker_req_id = item.at("request_id").get<std::uint64_t>();
                return true;
            }
        }
        return false;
    });
    assert(blocker_req_id != 0);

    // Park without preempt must return 409 Conflict
    {
        auto conflict = client->Post("/v1/control/sessions/blocker/park", auth,
                                     Json{{"target", "host"}, {"preempt", false}}.dump(),
                                     "application/json");
        assert(conflict && conflict->status == 409);
        const Json body = Json::parse(conflict->body);
        assert(body.at("state") == "running");
        assert(body.at("active_request_id").get<std::uint64_t>() == blocker_req_id);
    }

    // Enqueue 3 queued requests cleanly staggered so arrival_seq is strict
    auto post_queued = [&](const std::string& sid, std::int32_t prio) {
        return std::async(std::launch::async, [&, sid, prio] {
            auto c = make_client();
            const Json req = {
                {"model", "cp-test"},
                {"session_id", sid},
                {"priority", prio},
                {"messages", {{{"role", "user"}, {"content", "Say ok"}}}},
                {"max_tokens", 4},
                {"temperature", 0.0},
            };
            auto res = c->Post("/v1/chat/completions", auth, req.dump(), "application/json");
            if (res && res->status == 200) {
                std::lock_guard lock(order_mu);
                completion_order.push_back(sid);
            }
            return res;
        });
    };

    auto q_low_fut  = post_queued("q-low", 1);
    wait_until([&] {
        const Json reqs = Json::parse(client->Get("/v1/control/requests", auth)->body).at("requests");
        return reqs.size() >= 2;
    });
    auto q_mid_fut  = post_queued("q-mid", 5);
    wait_until([&] {
        const Json reqs = Json::parse(client->Get("/v1/control/requests", auth)->body).at("requests");
        return reqs.size() >= 3;
    });
    auto q_high_fut = post_queued("q-high", 10);
    wait_until([&] {
        const Json reqs = Json::parse(client->Get("/v1/control/requests", auth)->body).at("requests");
        return reqs.size() >= 4;
    });

    std::uint64_t q_low_id = 0, q_mid_id = 0;
    {
        const Json reqs = Json::parse(client->Get("/v1/control/requests", auth)->body).at("requests");
        assert(reqs.size() == 4);
        assert(reqs.at(0).at("session_id") == "q-high");
        assert(reqs.at(1).at("session_id") == "q-mid");
        assert(reqs.at(2).at("session_id") == "q-low");
        assert(reqs.at(3).at("session_id") == "blocker");
        q_mid_id = reqs.at(1).at("request_id").get<std::uint64_t>();
        q_low_id = reqs.at(2).at("request_id").get<std::uint64_t>();
    }

    // Reprioritize q-low from 1 -> 50 and cancel q-mid
    {
        auto pr = client->Post("/v1/control/requests/" + std::to_string(q_low_id) + "/priority",
                               auth, Json{{"priority", 50}}.dump(), "application/json");
        assert(pr && pr->status == 200);
        assert(Json::parse(pr->body).at("priority").get<std::int32_t>() == 50);

        auto cr = client->Delete("/v1/control/requests/" + std::to_string(q_mid_id), auth);
        assert(cr && cr->status == 200);
        const Json cbody = Json::parse(cr->body);
        assert(cbody.at("cancelled").get<bool>());
        assert(cbody.at("previous_state") == "queued");
    }

    // Preempt + park blocker so q-low (prio 50) executes BEFORE q-high (prio 10)
    {
        auto pk = client->Post("/v1/control/sessions/blocker/park", auth,
                               Json{{"target", "host"}, {"preempt", true}}.dump(),
                               "application/json");
        assert(pk && pk->status == 200);
        const Json pbody = Json::parse(pk->body);
        assert(pbody.at("state") == "parked_host");
        assert(pbody.at("vram_bytes").get<std::uint64_t>() == 0);
        assert(pbody.at("host_bytes").get<std::uint64_t>() > 0);
    }

    auto blocker_res = blocker_fut.get();
    assert(blocker_res && blocker_res->status == 499);
    auto q_mid_res = q_mid_fut.get();
    assert(q_mid_res && q_mid_res->status == 499);
    auto q_low_res = q_low_fut.get();
    assert(q_low_res && q_low_res->status == 200);
    // Strict Bitter-Lesson B3 contract: named session `q-low` stays retained in VRAM on the
    // sole lane (`max_concurrency=1`) and is NEVER silently evicted by `q-high` until explicitly
    // parked or deleted by the orchestrator.
    {
        const Json sessions = Json::parse(client->Get("/v1/control/sessions", auth)->body).at("sessions");
        bool saw_q_low_retained = false;
        for (const auto& s : sessions) {
            if (s.at("session_id") == "q-low" && s.at("state") == "retained_vram") {
                saw_q_low_retained = true;
            }
        }
        assert(saw_q_low_retained);
        auto del_low = client->Delete("/v1/control/sessions/q-low", auth);
        assert(del_low && del_low->status == 200);
    }
    auto q_high_res = q_high_fut.get();
    assert(q_high_res && q_high_res->status == 200);

    assert(completion_order.size() == 2);
    assert(completion_order[0] == "q-low");
    assert(completion_order[1] == "q-high");

    // Clean up remaining sessions and confirm telemetry returns to zero
    for (const char* sid : {"blocker", "q-low", "q-high"}) {
        auto d = client->Delete(std::string("/v1/control/sessions/") + sid, auth);
        assert(d && (d->status == 200 || d->status == 404));
    }
    const Json final_tel = Json::parse(client->Get("/v1/control/telemetry", auth)->body);
    assert(final_tel.at("kv_used_tokens").get<std::uint64_t>() == 0);
    assert(final_tel.at("host_used_bytes").get<std::uint64_t>() == 0);
    assert(final_tel.at("disk_used_bytes").get<std::uint64_t>() == 0);
    assert(final_tel.at("active_lanes").get<std::uint32_t>() == 0);
    assert(final_tel.at("queued_requests").get<std::uint32_t>() == 0);

    // /v1/control/qos lifecycle & validation (via isolated --control-port)
    {
        auto g0 = control_client->Get("/v1/control/qos", auth);
        assert(g0 && g0->status == 200);
        const Json q0 = Json::parse(g0->body);
        assert(!q0.at("enabled").get<bool>());
        assert(q0.at("vip_priority_threshold").is_null());
        assert(q0.at("background_decode_stride").get<std::uint32_t>() == 1);
        assert(q0.at("background_prefill_chunk_cap").is_null());
        assert(!q0.at("defer_background_prefill").get<bool>());
        assert(q0.at("isolate_vip_batch").get<bool>());
        assert(q0.at("vip_prefill_lanes").get<std::uint32_t>() == 0);
        assert(q0.at("queued_vip_requests").get<std::uint32_t>() == 0);
        assert(q0.contains("vip_only_rounds") && q0.contains("background_only_rounds"));

        // Reject invalid parameters cleanly (HTTP 400, including < 64 chunk cap)
        assert(control_client->Post("/v1/control/qos", auth,
                                    Json{{"background_decode_stride", 0}}.dump(),
                                    "application/json")->status == 400);
        assert(control_client->Post("/v1/control/qos", auth,
                                    Json{{"background_prefill_chunk_cap", 0}}.dump(),
                                    "application/json")->status == 400);
        assert(control_client->Post("/v1/control/qos", auth,
                                    Json{{"background_prefill_chunk_cap", 32}}.dump(),
                                    "application/json")->status == 400);
        assert(control_client->Post("/v1/control/qos", auth,
                                    Json{{"enabled", true}}.dump(),
                                    "application/json")->status == 400);
        assert(control_client->Post("/v1/control/qos", auth,
                                    Json{{"enabled", false}, {"vip_priority_threshold", 50}}.dump(),
                                    "application/json")->status == 400);

        // Configure QoS policy (legacy JSON omitting isolate_vip_batch defaults true) & verify >= 64
        auto p1 = control_client->Post(
            "/v1/control/qos", auth,
            Json{{"vip_priority_threshold", 50},
                 {"background_decode_stride", 4},
                 {"background_prefill_chunk_cap", 64},
                 {"defer_background_prefill", true}}
                .dump(),
            "application/json");
        assert(p1 && p1->status == 200);
        const Json q1 = Json::parse(p1->body);
        assert(q1.at("enabled").get<bool>());
        assert(q1.at("vip_priority_threshold").get<std::int32_t>() == 50);
        assert(q1.at("background_decode_stride").get<std::uint32_t>() == 4);
        assert(q1.at("background_prefill_chunk_cap").get<std::uint32_t>() == 64);
        assert(q1.at("defer_background_prefill").get<bool>());
        assert(q1.at("isolate_vip_batch").get<bool>());

        auto p2 = control_client->Post(
            "/v1/control/qos", auth,
            Json{{"defer_background_prefill", false},
                 {"background_prefill_chunk_cap", 256},
                 {"isolate_vip_batch", false}}
                .dump(),
            "application/json");
        assert(p2 && p2->status == 200);
        const Json q2 = Json::parse(p2->body);
        assert(q2.at("enabled").get<bool>());
        assert(q2.at("vip_priority_threshold").get<std::int32_t>() == 50);
        assert(q2.at("background_decode_stride").get<std::uint32_t>() == 4);
        assert(q2.at("background_prefill_chunk_cap").get<std::uint32_t>() == 256);
        assert(!q2.at("defer_background_prefill").get<bool>());
        assert(!q2.at("isolate_vip_batch").get<bool>());

        auto p3 = control_client->Post(
            "/v1/control/qos", auth,
            Json{{"enabled", false},
                 {"background_decode_stride", nullptr},
                 {"background_prefill_chunk_cap", nullptr},
                 {"defer_background_prefill", false},
                 {"isolate_vip_batch", true}}
                .dump(),
            "application/json");
        assert(p3 && p3->status == 200);
        const Json q3 = Json::parse(p3->body);
        assert(!q3.at("enabled").get<bool>());
        assert(q3.at("vip_priority_threshold").is_null());
        assert(q3.at("background_decode_stride").get<std::uint32_t>() == 1);
        assert(q3.at("background_prefill_chunk_cap").is_null());
        assert(!q3.at("defer_background_prefill").get<bool>());
        assert(q3.at("isolate_vip_batch").get<bool>());

        // Live VIP execution under isolate_vip_batch increments vip_only_rounds cleanly
        assert(control_client->Post("/v1/control/qos", auth,
                                    Json{{"vip_priority_threshold", 50},
                                         {"background_decode_stride", 4},
                                         {"isolate_vip_batch", true}}
                                        .dump(),
                                    "application/json")
                   ->status == 200);
        auto vip_live = client->Post(
            "/v1/chat/completions", auth,
            Json{{"model", "cp-test"},
                 {"priority", 100},
                 {"max_tokens", 4},
                 {"temperature", 0.0},
                 {"messages", {{{"role", "user"}, {"content", "Reply with one word."}}}}}
                .dump(),
            "application/json");
        assert(vip_live && vip_live->status == 200);
        const Json q_after_vip = Json::parse(control_client->Get("/v1/control/qos", auth)->body);
        assert(q_after_vip.at("vip_only_rounds").get<std::uint64_t>() > 0);
        assert(control_client->Post("/v1/control/qos", auth,
                                    Json{{"enabled", false},
                                         {"background_decode_stride", nullptr},
                                         {"background_prefill_chunk_cap", nullptr},
                                         {"defer_background_prefill", false},
                                         {"isolate_vip_batch", true}}
                                        .dump(),
                                    "application/json")
                   ->status == 200);
    }

    // Named session zero implicit eviction + POST /v1/control/prefix-cache/clear
    {
        const Json pinned_req = {
            {"model", "cp-test"},
            {"session_id", "pinned-vip"},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"messages", {{{"role", "user"}, {"content", "Keep this named session pinned."}}}},
        };
        auto r = client->Post("/v1/chat/completions", auth, pinned_req.dump(), "application/json");
        assert(r && r->status == 200);

        auto bad_clear = control_client->Post(
            "/v1/control/prefix-cache/clear", auth, Json{{"tier", "bogus"}}.dump(),
            "application/json");
        assert(bad_clear && bad_clear->status == 400);

        auto clear_res = control_client->Post(
            "/v1/control/prefix-cache/clear", auth, Json{{"tier", "all"}}.dump(),
            "application/json");
        assert(clear_res && clear_res->status == 200);
        const Json cj = Json::parse(clear_res->body);
        assert(cj.at("ok").get<bool>());
        assert(cj.at("tier") == "all");
        assert(cj.contains("cleared_vram_pages") && cj.contains("cleared_vram_tokens"));
        assert(cj.contains("cleared_host_entries") && cj.contains("cleared_disk_entries"));

        auto sres = control_client->Get("/v1/control/sessions", auth);
        assert(sres && sres->status == 200);
        const Json sjson = Json::parse(sres->body);
        bool found_pinned = false;
        for (const auto& s : sjson.at("sessions")) {
            if (s.at("session_id") == "pinned-vip") {
                found_pinned = true;
                assert(s.at("state") == "retained_vram");
                assert(s.at("vram_bytes").get<std::uint64_t>() > 0);
            }
        }
        assert(found_pinned);
        assert(control_client->Delete("/v1/control/sessions/pinned-vip", auth)->status == 200);
    }

    // Isolated --control-port sub-5ms responsiveness under 200 concurrent inference connections
    {
        assert(control_client->Get("/health")->status == 200);
        const Json jam_blocker = {
            {"model", "cp-test"},
            {"session_id", "jam-blocker"},
            {"max_tokens", 800},
            {"temperature", 0.0},
            {"messages", {{{"role", "user"}, {"content", "Write a very long sequence of numbers from one to five hundred."}}}},
        };
        auto blocker_fut = std::async(std::launch::async, [&] {
            auto cli = make_client();
            cli->set_read_timeout(10, 0);
            return cli->Post("/v1/chat/completions", auth, jam_blocker.dump(), "application/json");
        });
        wait_until([&] {
            auto r = control_client->Get("/v1/control/requests", auth);
            if (!r || r->status != 200) { return false; }
            const Json reqs_json = Json::parse(r->body);
            for (const auto& item : reqs_json.at("requests")) {
                if (item.at("session_id") == "jam-blocker" && item.at("state") == "running") {
                    return true;
                }
            }
            return false;
        });

        constexpr std::size_t kJamClients = 200;
        std::vector<std::thread> jam_threads;
        jam_threads.reserve(kJamClients);
        for (std::size_t i = 0; i < kJamClients; ++i) {
            jam_threads.emplace_back([&] {
                httplib::Client cli("127.0.0.1", options.port);
                cli.set_connection_timeout(2, 0);
                cli.set_read_timeout(1, 0);
                const Json req_body = {
                    {"model", "cp-test"},
                    {"max_tokens", 8},
                    {"temperature", 0.0},
                    {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                };
                (void)cli.Post("/v1/chat/completions", auth, req_body.dump(), "application/json");
            });
        }
        wait_until(
            [&] {
                auto r = control_client->Get("/v1/control/requests", auth);
                if (!r || r->status != 200) { return false; }
                return Json::parse(r->body).at("requests").size() >= 64;
            },
            5000ms);

        double max_control_ms = 0.0;
        for (int i = 0; i < 10; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            auto qr       = control_client->Get("/v1/control/qos", auth);
            auto rr       = control_client->Get("/v1/control/requests", auth);
            const auto t1 = std::chrono::steady_clock::now();
            assert(qr && qr->status == 200);
            assert(rr && rr->status == 200);
            const double half_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count() * 0.5;
            max_control_ms = std::max(max_control_ms, half_ms);
        }
        std::cout << "isolated control-port max RTT/2 under 200 inference conns: " << max_control_ms
                  << " ms\n";
        assert(max_control_ms < 5.0);

        for (auto& t : jam_threads) { t.join(); }
        auto del_blocker = control_client->Post(
            "/v1/control/sessions/jam-blocker/park", auth,
            Json{{"target", "host"}, {"preempt", true}}.dump(), "application/json");
        assert(del_blocker && (del_blocker->status == 200 || del_blocker->status == 404));
        (void)blocker_fut.get();
        (void)control_client->Delete("/v1/control/sessions/jam-blocker", auth);
        wait_until([&] {
            auto r = control_client->Get("/v1/control/telemetry", auth);
            if (!r || r->status != 200) { return false; }
            const Json tj = Json::parse(r->body);
            return tj.at("active_lanes").get<std::uint32_t>() == 0 &&
                   tj.at("queued_requests").get<std::uint32_t>() == 0;
        });
    }
}

void test_qos_policy_and_scope() {
    using sinfer::runtime::control::QosConfig;
    using sinfer::runtime::control::QosLaneState;
    using sinfer::runtime::control::ScopedQosPrefillCap;
    using sinfer::runtime::control::evaluate_qos_round;

    assert(ScopedQosPrefillCap::current() == 0);
    {
        ScopedQosPrefillCap outer(512);
        assert(ScopedQosPrefillCap::current() == 512);
        {
            ScopedQosPrefillCap inner(128);
            assert(ScopedQosPrefillCap::current() == 128);
            {
                ScopedQosPrefillCap passthrough(0);
                assert(ScopedQosPrefillCap::current() == 0);
            }
            assert(ScopedQosPrefillCap::current() == 128);
        }
        assert(ScopedQosPrefillCap::current() == 512);
    }
    assert(ScopedQosPrefillCap::current() == 0);

    QosConfig off;
    const QosLaneState mixed_lanes[] = {
        {0, 100, true, false, false},
        {1, -10, true, false, false},
        {2, -10, false, false, true},
    };
    const auto dec_off = evaluate_qos_round(off, mixed_lanes, 0);
    assert(!dec_off.vip_active);
    assert(dec_off.include_background_decode);
    assert(!dec_off.isolated_vip_round);
    assert(!dec_off.throttling_background);
    assert(dec_off.prefill_chunk_cap == 0);

    QosConfig cfg;
    assert(cfg.isolate_vip_batch);
    cfg.vip_priority_threshold       = 50;
    cfg.background_decode_stride     = 4;
    cfg.background_prefill_chunk_cap = 512;
    cfg.defer_background_prefill     = false;

    // Default isolate_vip_batch = true: pure VIP for (stride - 1) rounds, pure BG on stride-th round.
    for (std::uint64_t r = 0; r < 8; ++r) {
        const auto d = evaluate_qos_round(cfg, mixed_lanes, r);
        assert(d.vip_active);
        assert(d.throttling_background);
        assert(d.prefill_chunk_cap == 512);
        assert(d.active_vip_lanes == 1 && d.active_background_lanes == 2);
        assert(d.runnable_vip_decode_lanes == 1 && d.runnable_background_decode_lanes == 1);
        const bool expected_bg_only = ((r + 1) % 4) == 0;
        assert(d.include_background_decode == expected_bg_only);
        assert(d.include_vip_decode == !expected_bg_only);
        assert(d.background_only_round == expected_bg_only);
        assert(d.vip_only_round == !expected_bg_only);
        assert(d.isolated_vip_round == !expected_bg_only);
    }

    // stride = 1 with isolate_vip_batch = true alternates pure VIP / pure BG without mixing or starving.
    {
        QosConfig stride1_iso = cfg;
        stride1_iso.background_decode_stride = 1;
        for (std::uint64_t r = 0; r < 6; ++r) {
            const auto d = evaluate_qos_round(stride1_iso, mixed_lanes, r);
            assert(d.vip_active);
            const bool expect_bg = (r % 2) == 1;
            assert(d.include_background_decode == expect_bg);
            assert(d.include_vip_decode == !expect_bg);
            assert(d.background_only_round == expect_bg);
            assert(d.vip_only_round == !expect_bg);
        }
    }

    // Legacy non-isolated mode when isolate_vip_batch = false.
    {
        QosConfig non_iso = cfg;
        non_iso.isolate_vip_batch = false;
        for (std::uint64_t r = 0; r < 8; ++r) {
            const auto d = evaluate_qos_round(non_iso, mixed_lanes, r);
            assert(d.vip_active);
            assert(d.include_vip_decode);
            const bool expected_shared = ((r + 1) % 4) == 0;
            assert(d.include_background_decode == expected_shared);
            assert(!d.background_only_round);
        }
    }

    // Blind spot ① & ②: prefilling/stalled VIP activates protection immediately with 256-tok default cap.
    const QosLaneState vip_not_decoding[] = {
        {0, 50, false, false, true},
        {1, 50, true, true, false},
        {2, 0, true, false, false},
    };
    QosConfig default_cap_cfg;
    default_cap_cfg.vip_priority_threshold   = 50;
    default_cap_cfg.background_decode_stride = 4;
    const auto dec_stalled = evaluate_qos_round(default_cap_cfg, vip_not_decoding, 0);
    assert(dec_stalled.vip_active);
    assert(!dec_stalled.include_background_decode);
    assert(dec_stalled.vip_prefilling_lanes == 1);
    assert(dec_stalled.vip_stalled_lanes == 1);
    assert(dec_stalled.prefill_chunk_cap == 256);
    const auto dec_stalled_bg_tick = evaluate_qos_round(default_cap_cfg, vip_not_decoding, 3);
    assert(dec_stalled_bg_tick.vip_active);
    assert(dec_stalled_bg_tick.include_background_decode);
    assert(dec_stalled_bg_tick.background_only_round);

    // Queued VIP only: vip_active protects BG prefill while allowing active BG decodes to drain.
    const QosLaneState bg_only_lanes[] = {
        {2, 0, true, false, false},
        {3, 0, false, false, true},
    };
    const auto dec_queued_vip = evaluate_qos_round(default_cap_cfg, bg_only_lanes, 0, 1);
    assert(dec_queued_vip.vip_active);
    assert(dec_queued_vip.queued_vip_requests == 1);
    assert(dec_queued_vip.prefill_chunk_cap == 256);
    assert(dec_queued_vip.include_background_decode);
    assert(dec_queued_vip.background_only_round);

    // defer_background_prefill overrides chunk cap with deferral when VIP decodes.
    cfg.defer_background_prefill = true;
    const auto dec_defer = evaluate_qos_round(cfg, mixed_lanes, 0);
    assert(dec_defer.vip_active);
    assert(dec_defer.defer_background_prefill);
    assert(dec_defer.prefill_chunk_cap == 0);

    sinfer::runtime::control::TelemetrySnapshot tel{};
    assert(tel.mapped_slot_vram_bytes == 0);
    assert(tel.max_num_seqs == 0);
    assert(tel.max_model_len == 0);
    assert(!tel.yarn_enabled);
    assert(tel.rope_scaling_factor == 1.0);
    sinfer::runtime::control::PrefixCacheClearResult clr{};
    assert(clr.ok && clr.http_status == 200);
    (void)sinfer::runtime::control::TierTarget::Vram;

    // Multi-VIP ordering: strictly (priority DESC, arrival_seq ASC).
    {
        using sinfer::runtime::control::PriorityArrivalKey;
        using sinfer::runtime::control::priority_arrival_before;
        assert(priority_arrival_before(PriorityArrivalKey{100, 10}, PriorityArrivalKey{50, 1}));
        assert(priority_arrival_before(PriorityArrivalKey{50, 2}, PriorityArrivalKey{50, 5}));
        assert(!priority_arrival_before(PriorityArrivalKey{50, 5}, PriorityArrivalKey{50, 2}));
    }
}

} // namespace

int main() {
    test_priority_comparator();
    test_scoped_submit_control();
    test_openai_control_parsing();
    test_file_kv_store_shared_chunk_erase();
    test_qos_policy_and_scope();

    std::string discovered_artifact;
    const char* artifact = std::getenv("LUMENFOLD_CONTROL_PLANE_TEST_ARTIFACT");
    if (artifact != nullptr && std::string_view(artifact) == "none") {
        artifact = nullptr;
    } else {
        if (artifact == nullptr || *artifact == '\0') {
            artifact = std::getenv("LUMENFOLD_HOST_KV_TEST_ARTIFACT");
        }
        if (artifact != nullptr && std::string_view(artifact) == "none") {
            artifact = nullptr;
        } else if (artifact == nullptr || *artifact == '\0') {
        namespace fs = std::filesystem;
        std::vector<fs::path> dirs;
        if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
            dirs.push_back(fs::path(home) / ".cache/lumenfold/serve");
        }
        dirs.emplace_back("/home/lena/.cache/lumenfold/serve");
        std::string fallback_sinfer;
        for (const fs::path& dir : dirs) {
            std::error_code ec;
            if (!fs::is_directory(dir, ec)) { continue; }
            std::vector<fs::path> entries;
            for (const auto& entry : fs::directory_iterator(dir, ec)) {
                if (ec) { break; }
                entries.push_back(entry.path());
            }
            std::sort(entries.begin(), entries.end());
            for (const fs::path& p : entries) {
                const std::string ext  = p.extension().string();
                const std::string name = p.filename().string();
                if (name.rfind("qwen4exp-", 0) == 0 && ext == ".lumenfold") {
                    discovered_artifact = p.string();
                    break;
                }
                if (name.rfind("qwen4exp-", 0) == 0 && ext == ".sinfer" &&
                    fallback_sinfer.empty()) {
                    fallback_sinfer = p.string();
                }
            }
            if (!discovered_artifact.empty()) { break; }
        }
        if (discovered_artifact.empty()) { discovered_artifact = fallback_sinfer; }
        artifact = discovered_artifact.empty() ? nullptr : discovered_artifact.c_str();
        }
    }
    if (artifact != nullptr && *artifact != '\0') {
        run_http_integration_tests(artifact);
        std::cout << "PASS: control_plane CPU + GPU/HTTP integration tests\n";
    } else {
        std::cout << "PASS: control_plane CPU unit tests (set LUMENFOLD_CONTROL_PLANE_TEST_ARTIFACT for GPU/HTTP suite)\n";
    }
    return 0;
}
