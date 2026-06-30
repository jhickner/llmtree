// Anthropic Messages API client for one-shot file summaries.
//
// Adapted from ~/working/roguelike-c/src/llm.c: the CurlBuffer growable
// response buffer + write callback, the cJSON request builder, and the response
// parser are taken from there and trimmed to a single stateless call.

#include "summarize.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

#include <curl/curl.h>
#include "cJSON.h"

#define API_URL "https://api.anthropic.com/v1/messages"
#define REQUEST_TIMEOUT 30L
#define MAX_ATTEMPTS 2  // one retry on transient failure

// Build the system prompt for a requested word cap.
static void make_system_prompt(int words, char *buf, size_t size) {
    snprintf(buf, size,
        "You identify source files. Given a filename and a portion of its "
        "contents, describe what the file is and its purpose in at most %d words. "
        "Be concise and factual. No preamble, no markdown, no quotes.", words);
}

// Roughly scale the output token budget to the requested word cap.
static int tokens_for(int words) {
    int t = words * 3 + 32;
    if (t < 64) t = 64;
    if (t > 1500) t = 1500;
    return t;
}

// ----------------------------------------------------------
// Growable response buffer + cURL write callback (from llm.c:65-87)
// ----------------------------------------------------------

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} CurlBuffer;

static size_t curl_write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    size_t total = size * nmemb;
    CurlBuffer *buf = (CurlBuffer *)userdata;
    size_t needed = buf->len + total + 1;
    if (needed > buf->cap) {
        size_t new_cap = buf->cap * 2;
        if (new_cap < needed) new_cap = needed;
        char *new_data = realloc(buf->data, new_cap);
        if (!new_data) return 0;
        buf->data = new_data;
        buf->cap = new_cap;
    }
    memcpy(buf->data + buf->len, ptr, total);
    buf->len += total;
    buf->data[buf->len] = '\0';
    return total;
}

// ----------------------------------------------------------
// Request JSON (simplified from llm.c:93-181 — single user turn, no tools)
// ----------------------------------------------------------

static char *build_request_json(const char *model, const char *user_content,
                                const char *system_prompt, int max_tokens) {
    cJSON *root = cJSON_CreateObject();
    if (!root) return NULL;

    cJSON_AddStringToObject(root, "model", model);
    cJSON_AddNumberToObject(root, "max_tokens", max_tokens);

    cJSON *system_arr = cJSON_AddArrayToObject(root, "system");
    cJSON *sys_block = cJSON_CreateObject();
    cJSON_AddStringToObject(sys_block, "type", "text");
    cJSON_AddStringToObject(sys_block, "text", system_prompt);
    cJSON_AddItemToArray(system_arr, sys_block);

    cJSON *messages = cJSON_AddArrayToObject(root, "messages");
    cJSON *msg = cJSON_CreateObject();
    cJSON_AddStringToObject(msg, "role", "user");
    cJSON_AddStringToObject(msg, "content", user_content);
    cJSON_AddItemToArray(messages, msg);

    char *json_str = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    return json_str;
}

// ----------------------------------------------------------
// Response parsing (from llm.c:187-220)
// ----------------------------------------------------------

static bool parse_response(const char *json_str, char *out_text, size_t out_size) {
    cJSON *root = cJSON_Parse(json_str);
    if (!root) return false;

    cJSON *error = cJSON_GetObjectItemCaseSensitive(root, "error");
    if (error) {
        cJSON *msg = cJSON_GetObjectItemCaseSensitive(error, "message");
        if (cJSON_IsString(msg) && msg->valuestring) {
            snprintf(out_text, out_size, "API error: %s", msg->valuestring);
        } else {
            snprintf(out_text, out_size, "Unknown API error");
        }
        cJSON_Delete(root);
        return false;
    }

    cJSON *content = cJSON_GetObjectItemCaseSensitive(root, "content");
    if (!cJSON_IsArray(content) || cJSON_GetArraySize(content) == 0) {
        cJSON_Delete(root);
        return false;
    }

    cJSON *first = cJSON_GetArrayItem(content, 0);
    cJSON *text = cJSON_GetObjectItemCaseSensitive(first, "text");
    if (!cJSON_IsString(text) || !text->valuestring) {
        cJSON_Delete(root);
        return false;
    }

    snprintf(out_text, out_size, "%s", text->valuestring);
    cJSON_Delete(root);
    return true;
}

// Collapse newlines/runs of whitespace so each summary is a single tidy line.
static void flatten_whitespace(char *s) {
    char *w = s;
    bool in_space = false;
    for (const char *r = s; *r; r++) {
        unsigned char c = (unsigned char)*r;
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            in_space = true;
            continue;
        }
        if (in_space && w != s) *w++ = ' ';
        in_space = false;
        *w++ = (char)c;
    }
    *w = '\0';
}

// ----------------------------------------------------------
// Single API call with one retry on transient failure (adapted llm.c:226-291)
// ----------------------------------------------------------

bool summarize(const char *api_key, const char *model, const char *user_content,
               int max_words, char *out, size_t out_size) {
    if (out_size == 0) return false;
    out[0] = '\0';
    if (max_words < 1) max_words = 1;

    char system_prompt[512];
    make_system_prompt(max_words, system_prompt, sizeof(system_prompt));

    char *request_json = build_request_json(model, user_content, system_prompt,
                                            tokens_for(max_words));
    if (!request_json) {
        snprintf(out, out_size, "failed to build request");
        return false;
    }

    char auth_header[512];
    snprintf(auth_header, sizeof(auth_header), "x-api-key: %s", api_key);

    bool success = false;
    for (int attempt = 0; attempt < MAX_ATTEMPTS && !success; attempt++) {
        CURL *curl = curl_easy_init();
        if (!curl) {
            snprintf(out, out_size, "failed to init curl");
            break;
        }

        CurlBuffer response_buf = { .data = malloc(4096), .len = 0, .cap = 4096 };
        if (!response_buf.data) {
            curl_easy_cleanup(curl);
            snprintf(out, out_size, "out of memory");
            break;
        }
        response_buf.data[0] = '\0';

        struct curl_slist *headers = NULL;
        headers = curl_slist_append(headers, auth_header);
        headers = curl_slist_append(headers, "anthropic-version: 2023-06-01");
        headers = curl_slist_append(headers, "content-type: application/json");

        curl_easy_setopt(curl, CURLOPT_URL, API_URL);
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request_json);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_buf);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, REQUEST_TIMEOUT);

        CURLcode res = curl_easy_perform(curl);
        long http_code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);

        bool transient = false;
        if (res != CURLE_OK) {
            snprintf(out, out_size, "request failed: %s", curl_easy_strerror(res));
            transient = true;  // connection-level error — worth one retry
        } else if (http_code == 429 || http_code >= 500) {
            // Rate-limited or server error: surface the API message but retry.
            if (!parse_response(response_buf.data, out, out_size) || out[0] == '\0') {
                snprintf(out, out_size, "HTTP %ld", http_code);
            }
            transient = true;
        } else if (parse_response(response_buf.data, out, out_size)) {
            success = true;
        } else if (out[0] == '\0') {
            snprintf(out, out_size, "failed to parse response");
        }
        // else: parse_response filled an error message (non-transient) — keep it.

        curl_slist_free_all(headers);
        curl_easy_cleanup(curl);
        free(response_buf.data);

        // Back off briefly before a retry (1s, then 2s).
        if (transient && attempt + 1 < MAX_ATTEMPTS) {
            struct timespec ts = { .tv_sec = attempt + 1, .tv_nsec = 0 };
            nanosleep(&ts, NULL);
        }
    }

    free(request_json);
    if (success) flatten_whitespace(out);
    return success;
}
