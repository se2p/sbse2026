# LLM recordings

The three JSON files contain the pre-existing teaching recordings. Legacy entries
map the SHA-256 hash of the exact prompt to an answer string. The available files
do not establish the generating model/version, request settings or collection
time; do not present them as a reproducible sample from a specified model.

`sbse_support.llm_client` defaults to `LLM_MODE=replay`. A miss raises `KeyError`
and never invokes an endpoint or CLI. Live mode (`LLM_MODE=live`) deliberately
bypasses recordings. Its new entries have a key computed from the exact prompt,
model, endpoint, temperature and prompt revision, and store that request metadata,
answer and UTC collection time. Legacy entries are preserved. New entries can be
replayed with matching settings.

The temperature is currently zero. Cache replay, rather than that temperature,
is what makes an answer repeatable. Cached answer repetitions do not measure
model-output variability. Invalid HTTP responses, failed CLI calls and empty
answers are not recorded.

Prompts are intentionally preserved where recorded answers are reused. The
controlled readability pair is present in the original tournament; a reversed
presentation is evaluated only if its answer has been recorded or live mode has
been explicitly selected. Absence of that recording leaves position bias
unmeasured, rather than inventing a verdict.
