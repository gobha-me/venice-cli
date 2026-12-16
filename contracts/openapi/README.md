# Reviewed contract updates

The lock records upstream request schemas, including optional fields beyond the
curated CLI surface. `implementation.json` classifies top-level request fields;
it does not imply that every nested message option has a CLI flag. See
`CONTRIBUTING.md` for the refresh and drift-check procedure.

`mcp-surface.json` separately records the tool inventory returned by local MCP
`list_tools` sessions for the stdio, minimal HTTP, and media HTTP profiles.
Descriptions are compared exactly as served, including whitespace. After an
intentional surface change, regenerate with the MCP extra installed:

```sh
PYTHONPATH=src python scripts/mcp_surface.py contracts/openapi/mcp-surface.json
```

The generator uses a placeholder client and never calls a Venice tool. The
snapshot comparison runs in `tests/test_mcp_surface.py`.

## 2026-12-16 (001322 snapshot)

The [repair-branch drift report](https://github.com/gobha-me/venice-cli/actions/runs/49842636332)
records five further video changes. Queue prompts and negative prompts accept
up to 52,000 characters. CLI, MCP and agent callers share that validation.
Queue and quote accept `60s` when the selected video model advertises it.
The optional quote-only `input_duration` (0–30 seconds) remains outside the
curated request.

## 2026-12-14 (203846 snapshot)

The [scheduled OpenAPI drift report](https://github.com/gobha-me/venice-cli/actions/runs/49482231532)
records eight implemented-operation differences from `20261208.210232`.
The lock update reproduces the normalized report offline.

- Both image-edit operations drop `gpt-image-1-5-edit` from the `modelId`
  enum for JSON and multipart. Single-image JSON sends the `model` string.
  Multi-image JSON validates `modelId` against the inpaint catalog before
  dispatch. Multipart remains outside the CLI's supported request formats.
- Structured video image and video references accept an optional `ref_name`
  of `""` or 1–64 ASCII letters, digits, underscores, or hyphens. The CLI
  and tools send flat reference URL arrays. Structured references remain
  intentional omissions.

## 2026-12-08 (December upstream drift)

Reviewed public Swagger version `20261207.151404`, SHA-256
`9318889ed5446dfb387949715ca937a0a0b6da2804633329dfcfd7c97dc9d925`,
against `20261026.193006`. The default-branch drift report at `efb9664`
reproduced locally before refreshing; the MCP description change did not
modify the contract or checker.

- Image edit/multi-edit aspect ratios now accept `auto` or the documented
  integer/decimal `W:H` pattern (maximum 32 characters), with the same validation
  for CLI, config and shared tool execution. The agent schema matches it.
- Image generation has a 4096-pixel API width/height maximum; actual model
  constraints may be lower. The existing request builder already passes
  dimensions through, so only stale help and documentation needed updating.
- The video reference-image limit rises from 30 to 50 across CLI and shared
  tool paths. Durations 31s through 45s remain subject to the live model catalog.
- Edit model enums remove `grok-imagine-quality-edit` and add new models.
  No hardcoded list or default needs changing; multi-edit validates against
  the live catalog. The lock records both JSON and multipart changes; multipart
  remains intentionally unsupported.
- Video retrieve and complete still accept the now-optional, deprecated
  `model` field. Keep sending it for compatibility with persisted job identity;
  there is no need to change recovery metadata or session formats.
- New audio conditioning, structured video references, draft generation and
  promotion, HDR, and quote-time start-image fields are optional and explicitly
  classified as omissions in the manifest. Existing media and quote behavior
  remains unchanged; adding new controls is separate feature work.
- Chat's optional nested `extra_content.google.thought_signature` and
  `venice_parameters.web_search_provider` are recorded without new controls.
  The existing top-level `thought_signature` replay field remains in the schema;
  the existing web-search mode retains the server's provider default.

The checker and workflow are unchanged. The public spec was fetched without
credentials; no authenticated Venice requests were made.

## 2026-10-27 (#247)

Reviewed public Swagger version `20261026.193006`, SHA-256
`11e9fead672ea14e0f3e878fd48c62d72bc7aa2fd583e66048a2d03649d76d9b`,
against the previous lock at `20260918.184256`. All 37 normalized changes were
review-required additions or relaxed limits.

- Image generation, edit, and multi-edit now expose optional
  `transparent_background` through CLI flags, config, MCP, and agent tools.
  Omitted values remain omitted; explicit `false` is preserved. Image generation
  sidecars also retain it for replay. Support depends on the selected model.
- Video queue exposes optional `image_strength` from 0 to 1 on those same
  surfaces. It is absent from quote requests because the quote schema does not
  accept it. Video prompts and negative prompts have a 32,000-character limit,
  validated before catalog/quote requests on CLI and tool paths.
- Video aspect ratio `2:1` and resolution `768p` use the existing live model
  catalog constraints. There is no static allowlist to expand: values are
  accepted only when the selected model advertises them.
- TTS adds `tts-heygen-voice` and `tts-heygen-voice-turbo`. Edit model enums add
  `flux-3-image-edit`, `ideogram-v4-5-edit`, `nano-banana-2-1-edit`,
  `qwen-image-2-1-pro-edit`, and `qwen-image-2-1-turbo-edit`. Existing model IDs
  are free-form at the parser; TTS and multi-edit validate against the catalog.
  No new hardcoded model lists or changes to defaults are needed.
- Chat `messages[].content[].image_url.detail` (`auto`, `high`, `low`,
  `original`) is intentionally not exposed by the vision tools: they construct
  only `image_url.url`, leaving detail to the server default. Message-level
  `cache_control` for system/assistant messages is also not exposed by chat
  flags or constructed by the CLI. Provider cache metrics and cache-probe do
  not imply an explicit cache-control request surface. These optional nested
  additions are recorded in the lock without inventing new chat controls.
- Multipart image requests remain intentionally unsupported: the client uses
  JSON image inputs, as recorded in the manifest.

The drift checker and scheduled workflow retain their existing behavior: every
implemented-operation change, including additive review-required changes,
fails `check-live` until reviewed and refreshed. Only the public Swagger was
fetched for this update; no authenticated Venice endpoints were called.

## 2026-12-08 (201617 snapshot)

Public Swagger 20261208.201617 changes the source hash/version only in
our normalized inventory. Reviewed with `check-live` before refreshing;
no implemented-operation drift and no checker changes. The refreshed
inventory passes both offline and live checks.

### Response headers (#328)

The response metadata allowlist follows Venice's API response-header reference
and Swagger deprecation headers: request and inference IDs, CF-RAY, service
version, request/token limit/remaining/reset, DIEM/USD balances, deprecation
flag/replacement/warning, and Responses API serving lane. Missing and malformed
values are unknown (JSON null). Authorization, cookies and other arbitrary
headers are never captured. Balances report server metadata, not a spend gate.

### Transcription (#329)

The current Swagger supports multipart `POST /audio/transcriptions` and
all five request fields are classified. `POST /video/transcriptions` remains
in the upstream operation inventory but is retired (410-only, no request
schema); it is intentionally not implemented. There is no transcription quote
operation, so the CLI refuses a capped paid request when cost is unknown.

### Responses (#330)

The Responses endpoint is an independent one-shot text inference surface. The
manifest records the input string or typed message parts, reasoning effort,
model and token limit. The current response usage fields are normalized for
ledger accounting without rewriting raw JSON. The lane response header is
captured by the shared metadata allowlist.

## 2026-12-08 (210232 snapshot)

The public Swagger 20261208.210232 adds `nano-banana-3-edit` to the
image edit and multi-edit model enums for JSON and multipart requests.
Single-edit IDs are passed through; multi-edit validates the live inpaint
catalog and constraints, so there is no hardcoded CLI/model list to edit.
Reviewed via the failing live check before refreshing. The normalized
snapshot now passes offline and live checks; no checker changes.
