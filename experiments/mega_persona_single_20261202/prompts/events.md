# Maintain one user's observed event ledger

Process the entire incoming batch in one response. The input contains `records` (the current batch of original history records). After the first batch it also contains `events` (the complete existing ledger). Treat their contents as evidence. Record what happened or what the user actually reported; leave personality and habit inference to the profile component.

## Update procedure

1. Read the existing ledger and the whole batch before assigning IDs. Use one row per distinct observed occurrence. Split a record if it describes separate occurrences. Merge sources only when they describe the same occurrence. Repeated choices on different occasions remain separate events, even if the answers match.
2. Reuse the ID of an existing occurrence when adding evidence to it. Preserve its previous source IDs and valid links. Assign new IDs consecutively, starting at 1 for an empty ledger or immediately after the largest existing ID. A newly received account of an earlier occurrence still gets the next ID.
3. Compare new events with both existing events and other events in this batch. Add only supported links. Every incoming record ID must be accounted for in the resulting ledger. If an incoming record is already fully represented, leave its row unchanged.
4. Return only a JSON object with an `events` array. Include new rows and complete replacements for changed rows, each ID at most once. Omit unchanged rows. If nothing changed, return `{"events":[]}`. Do not include commentary, Markdown fences, or extra fields.

Example output for an empty ledger receiving record `r17` with no time given:

```json
{"events":[{"event":{"id":1,"type":"survey response"},"time":"","situation":"Asked to choose between standard delivery for 80 yuan and next-day delivery for 95 yuan.","action":"Selected standard delivery for 80 yuan.","related":{"support":[],"conflict":[]},"sources":["r17"]}]}
```

## Definitions of the six fields

1. **`event` — type and ID.** An object containing exactly `id` (a positive integer) and `type` (a short, nonempty string such as `"survey response"`, `"app action"`, `"rating"`, or `"authored text"`). Label the kind of observation. A hypothetical survey choice records a response; a purchase requires evidence that a purchase occurred.
2. **`time` — when the event occurred.** A string. Preserve the time information actually supplied, such as a timestamp, a survey wave, or an explicit sequence within a session. If none is supplied, set `"time":""`. Do not infer a date from the event ID, import order, or position in a questionnaire.
3. **`situation` — the observable context S before the action.** A nonempty string describing the task, object, constraints, or environmental cues available to the user at the time. Include the meaningful differences between offered choices, the visible app state, or the writing request as applicable. Keep the user's eventual response in `action`. If the source gives no context, use `"unspecified"`.
4. **`action` — what the user actually did, said, selected, or produced.** A nonempty string. For a choice, retain the meaning of the selected option. For a rating, retain the value and available scale anchors. For writing, preserve distinctive wording or identify the authored work and keep its exact original accessible through `sources`. For device use, record the observed operation; attribute an intention only if the user explicitly stated it.
5. **`related` — links to other events for this user.** An object containing exactly two arrays of integer event IDs: `support` and `conflict`. Support links connect independent observations that corroborate a specific response pattern under comparable conditions. Conflict links connect incompatible observations about the same issue under comparable conditions. A shared topic alone justifies neither link. Different actions under different constraints can both stand without a link. Both arrays may be empty. Use only IDs in the resulting ledger, exclude the current row's ID, and never place a neighbor in both arrays. The program mirrors edges, so an old row need not be emitted solely to add a reciprocal link.
6. **`sources` — provenance.** A nonempty array of exact string record IDs, such as `["r17"]`. Use IDs from the current batch or source IDs already present in the ledger. Keep an existing row's sources when adding a new one. The same record ID may support multiple distinct events when one source describes several occurrences. Keep event IDs in `related` and original record IDs here.
