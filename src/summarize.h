#ifndef LLMTREE_SUMMARIZE_H
#define LLMTREE_SUMMARIZE_H

#include <stdbool.h>
#include <stddef.h>

// Default model. Haiku is chosen for speed/cost; override with -m.
#define LLMTREE_DEFAULT_MODEL "claude-haiku-4-5"

// Default word cap requested per summary.
#define LLMTREE_DEFAULT_WORDS 25

// Call the Anthropic Messages API once and write a short summary into `out`.
//
// Thread-safe: each call creates and destroys its own CURL handle, so many
// summarize() calls can run concurrently on different threads. The caller must
// have invoked curl_global_init() once before spawning threads.
//
// `user_content` is the full user-message body (e.g. filename + file head).
// `max_words` caps the summary length (>= 1); the request's max_tokens is scaled
// to match. On success returns true and `out` holds the model's summary. On
// failure returns false and `out` holds a human-readable error message. `out` is
// always NUL-terminated (assuming out_size > 0). Performs one retry on transient
// failures (connection error, HTTP 429, or HTTP >= 500).
bool summarize(const char *api_key, const char *model, const char *user_content,
               int max_words, char *out, size_t out_size);

#endif // LLMTREE_SUMMARIZE_H
