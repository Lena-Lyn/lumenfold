#define SINFER_IMAGE_ENCODE_ADMISSION_ONLY
#include "family/impl/runtime/request_plan_impl.h"
#undef SINFER_IMAGE_ENCODE_ADMISSION_ONLY

#include "serve/http_server.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

namespace {

using Json = nlohmann::json;
using sinfer::serve::ServeOptions;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    ServeOptions options;
    options.max_request_bytes = 1234;

    const sinfer::serve::ApiError media_budget = sinfer::serve::request_error_to_api_error(
        sinfer::RequestError(sinfer::RequestErrorKind::MediaBudgetExceeded,
                             "vision tokens exceed processor budget"));
    failures += check(media_budget.status == 400 && media_budget.code == "media_budget_exceeded",
                      "media resource rejection did not map to HTTP 400");
    using sinfer::family::detail::ImageEncodeAdmission;
    using sinfer::family::detail::image_encode_admission;
    using sinfer::family::detail::image_encode_waits_for_pages;
    using sinfer::family::detail::kImageEncodeWaitsForPages;
    const auto admit = [](std::uint64_t hole, std::uint64_t prompt, std::uint32_t free,
                          std::uint32_t capacity) {
        return image_encode_admission(hole, prompt, free, capacity);
    };
    failures += check(admit(10, 5, 100, 100) == ImageEncodeAdmission::Hold,
                      "an image that fits in a free pool was not admitted");
    failures += check(admit(10, 5, 15, 100) == ImageEncodeAdmission::Hold,
                      "an image that exactly fits the free pages was not admitted");
    failures += check(admit(10, 5, 14, 100) == ImageEncodeAdmission::Wait,
                      "an image that fits the pool but not the free pages was refused");
    failures += check(admit(10, 5, 0, 100) == ImageEncodeAdmission::Wait,
                      "an image with no free pages was refused instead of parked");
    failures += check(admit(90, 20, 100, 100) == ImageEncodeAdmission::Refuse,
                      "an image that cannot fit even alone was parked");
    failures += check(admit(90, 20, 50, 100) == ImageEncodeAdmission::Refuse,
                      "an image that cannot fit in the whole pool was parked while neighbors ran");
    failures += check(admit(static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1, 0, 100,
                            100) == ImageEncodeAdmission::Refuse,
                      "a hole past the page counter was parked");
    const sinfer::RequestError busy(sinfer::RequestErrorKind::Overloaded, std::string(kImageEncodeWaitsForPages));
    const sinfer::RequestError alone(sinfer::RequestErrorKind::MediaBudgetExceeded,
                                     "image encode workspace does not fit in free KV pages");
    const sinfer::RequestError bound(sinfer::RequestErrorKind::MediaBudgetExceeded,
                                     "image encode workspace exceeds --media-live-mib");
    failures += check(image_encode_waits_for_pages(busy) && !image_encode_waits_for_pages(alone) &&
                          !image_encode_waits_for_pages(bound) &&
                          !image_encode_waits_for_pages(sinfer::RequestError(
                              sinfer::RequestErrorKind::Overloaded, "inference request queue is full")),
                      "image-workspace waiting was confused with a real refusal or a full queue");
    const sinfer::serve::ApiError busy_http = sinfer::serve::request_error_to_api_error(busy);
    failures += check(busy_http.code != "media_budget_exceeded",
                      "a busy image encode was reported as media_budget_exceeded");
    const sinfer::serve::ApiError alone_http = sinfer::serve::request_error_to_api_error(alone);
    const sinfer::serve::ApiError bound_http = sinfer::serve::request_error_to_api_error(bound);
    failures += check(alone_http.status == 400 && alone_http.code == "media_budget_exceeded" &&
                          bound_http.status == 400 && bound_http.code == "media_budget_exceeded",
                      "an image that cannot fit in an empty pool was not refused before generation");
    const sinfer::serve::ApiError context_limit = sinfer::serve::request_error_to_api_error(
        sinfer::RequestError(sinfer::RequestErrorKind::ContextLengthExceeded,
                             "prepared prompt has 200 tokens, exceeding Engine max_context 128"));
    failures +=
        check(context_limit.status == 400 && context_limit.code == "context_length_exceeded" &&
                  context_limit.message.find("200 tokens") != std::string::npos &&
                  context_limit.message.find("128") != std::string::npos,
              "context rejection lost its HTTP classification or capacity details");
    const sinfer::serve::ApiError cancelled =
        sinfer::serve::request_error_to_api_error(sinfer::RequestError(
            sinfer::RequestErrorKind::Cancelled, "request cancelled during preparation"));
    failures += check(cancelled.status == 499 && cancelled.code == "client_disconnected",
                      "preparation cancellation did not retain its HTTP classification");

    httplib::Request messages_request;
    messages_request.path = "/v1/messages";
    httplib::Response messages_response;
    messages_response.status = 413;
    const auto messages_result =
        sinfer::serve::handle_unrendered_http_error(options, messages_request, messages_response);
    const Json messages_body = Json::parse(messages_response.body);
    failures += check(messages_result == httplib::Server::HandlerResponse::Handled &&
                          messages_body.at("type") == "error" &&
                          messages_body.at("error").at("type") == "invalid_request_error" &&
                          messages_body.at("error").at("message").get<std::string>().find(
                              "1234 bytes") != std::string::npos,
                      "empty Anthropic 413 did not become a payload-limit error");

    httplib::Request openai_request;
    openai_request.path = "/v1/responses";
    httplib::Response openai_response;
    openai_response.status = 413;
    const auto openai_result =
        sinfer::serve::handle_unrendered_http_error(options, openai_request, openai_response);
    const Json openai_body = Json::parse(openai_response.body);
    failures += check(openai_result == httplib::Server::HandlerResponse::Handled &&
                          openai_body.at("error").at("code") == "request_too_large" &&
                          openai_body.at("error").at("message").get<std::string>().find(
                              "1234 bytes") != std::string::npos,
                      "empty OpenAI 413 did not become a payload-limit error");

    httplib::Response authored_response;
    authored_response.status = 413;
    authored_response.set_content(R"({"error":{"code":"application_error"}})", "application/json");
    const std::string authored_body = authored_response.body;
    const auto authored_result =
        sinfer::serve::handle_unrendered_http_error(options, openai_request, authored_response);
    failures += check(authored_result == httplib::Server::HandlerResponse::Unhandled &&
                          authored_response.body == authored_body,
                      "application-authored 413 was overwritten by the payload-limit handler");

    httplib::Response other_response;
    other_response.status = 400;
    const auto other_result =
        sinfer::serve::handle_unrendered_http_error(options, openai_request, other_response);
    failures += check(other_result == httplib::Server::HandlerResponse::Unhandled &&
                          other_response.body.empty(),
                      "non-413 response was changed by the payload-limit handler");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
