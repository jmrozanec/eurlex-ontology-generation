# Gold rules: annotation guide (v3)
Purpose: a hand-checked list of every normative rule in each sample act, written from the official text only, so model output can be scored against it (precision, recall, error classes). Ground truth = the official English text from the Publications Office (CELLAR), saved as `source/<CELEX>.txt`.

This folder: 11 acts, 283 rows (gold v3: drafted blind, audited against the text, then reviewed by hand; 2026-11-06 to 2026-11-10). The scorer's FROZEN.json pins the SHA-256 of every CSV and source text here.

## Blindness (hard rule)
Write gold rules from `source/<CELEX>.txt` only. Do not open any model output (run folders, the repo's data/ folders) and do not use memory of what a model produced. Gold rules that echo model output make the score meaningless.

## What is a rule
A provision that creates, removes or limits what someone must, must not, or may do.
- **duty**: obligation. Cues: "shall", "must", "is required to", "shall ensure", "shall notify", "shall bring into force".
- **prohibition**: "shall be prohibited", "shall not", "it is prohibited to", "no ... shall".
- **permission**: "may", "is authorised to", "shall be allowed", "by way of derogation ... may", approvals and authorisations granted by the act (e.g. "X is approved as an active substance ... subject to the conditions in the Annex" → permission for the use/placing on the market, with the conditions as constraints).
- **none** (meta provisions, kept because they matter for the ODRL gaps): amending instructions ("Article 3 is replaced by the following"), entry into force, date of application, expiry, repeal. Use rule_type `none` with the right flag.
Not rules: recitals (whereas clauses), citations ("Having regard to"), definitions, purely descriptive statements, addressee clauses ("This Decision is addressed to the Member States"), signature blocks.

## Granularity
- One row per distinct assignee × action. A paragraph with points (a), (b), (c) that each set a separate obligation → one row per point. A single obligation listing several objects ("shall notify the date, the quantity and the place") → one row, objects in `target`.
- Text inserted into another act by an amending provision: if the inserted text itself sets rules (e.g. a new Article 4(1a) saying "Member States shall take measures..."), record each such rule as its own row (duty/prohibition/permission) with flag `amendment` and `article` naming both (e.g. `Art. 1(1) [inserting Art. 4(1a) Dir 94/62/EC]`), and also one `none` row for the amending instruction itself.
- An exception gets its own row and points to the rule it derogates from in `exception_of`.
- Annex content counts when it sets rules (conditions of use, certificate requirements). Use `article` = `Annex I, point 3` etc.

## Columns (CSV, UTF-8, comma-separated, quoted where needed)
| column | content |
|---|---|
| gold_id | `<CELEX>-001`, `-002`, ... in text order |
| CELEX | the act |
| article | where the rule is, as precise as possible: `Art. 3(2)(b)`, `Art. 5a(1) second subparagraph`, `Annex II, point 1.2` |
| rule_type | duty · prohibition · permission · none |
| assignee | who must/may/must not (the duty bearer or permission holder), as named in the text: "Member States", "the competent authority", "investment firms", "the Commission", "any person". Use "unspecified" if the text is passive with no actor |
| action | short verb phrase in the text's terms: "sell", "notify the Commission", "grant authorisation", "use recycled hot water" |
| target | what the action is about: "transferable securities issued by entities listed in Annex III", "lightweight plastic carrier bags" |
| constraints | conditions, time limits, places, amounts, procedures, separated by ` ; ` e.g. `issued after 1 August 2014 ; maturity exceeding 90 days`. Empty if none |
| exception_of | gold_id of the rule this one derogates from or limits; empty otherwise |
| flags | any of `exception ; nested_condition ; sanction ; amendment ; validity`, separated by ` ; ` (exception: derogation/unless/except; nested_condition: condition that itself has a condition or alternatives; sanction: penalties or consequences of breach; amendment: changes another act; validity: entry into force, application dates, deadlines, expiry, duration) |
| quote | exact words copied from source/<CELEX>.txt that carry the rule (verbatim substring, at most ~300 characters; one contiguous span, no ellipsis). The scorer uses it to find the rule's chunk |
| confidence | high · medium · low (low = unsure whether it is a rule, which type, or who the assignee is) |
| notes | why, when confidence is not high, or anything a reviewer should look at |

## Conventions (v2, applied to all 11 files; each changed row says so in `notes`)
- **validity** = calendar dates and periods (by 31 December 2018, until 11 July 2027, from 1 October 2018), entry into force, application, expiry, repeal, durations of an approval or licence, transposition deadlines, and deadlines tied to the act's entry into force. Not validity: relative operational timing ("immediately", "without undue delay", "before the contract is signed", "within two working days after"); that goes in `constraints` only.
- **Lifted duty** ("paragraph 2 shall not apply", "except where (a)-(c)"): rule_type permission, flag exception, `exception_of` = the rule(s) lifted.
- **exception_of** may list several ids, separated by ` ; `.
- **Derogation from another act** ("By way of derogation from Article 16(3) of Regulation (EC) No 2535/2001"): flag exception, `exception_of` empty, the derogated article in `notes`. Flag it only when the text words it as a derogation, exception or "unless"; an approval that recitals call a derogation is not flagged.
- **Repeal**: rule_type none, flags `amendment ; validity`.
- **Transitional measures**: a relaxed value for a period is a duty with flags exception and validity, pointing to the normal rule; a delayed start date only is `none` with validity.
- **Alternatives within one obligation** (either (a) or (b); several triggers for one power): one row, flag nested_condition. Separate paragraphs stay separate rows.
- **Passive rules with no named actor**: assignee "unspecified"; the likely actor in `notes` as [inferred]. For scoring, an "unspecified" gold assignee matches any model assignee.
- **Known gap**: the role table in the 32018D0559 Annex (R/A/S/C/I per process) is not encoded: the text export loses its column positions.

## Rules of thumb
- Prefer the text's own words over paraphrase in assignee/action/target.
- "Member States shall ensure that X does Y" → duty, assignee Member States, action "ensure that X does Y".
- "X shall be subject to prior authorisation" → duty on whoever acts (or "unspecified"), plus a permission row for the authorising authority if the text gives it discretion ("may grant").
- Penalty clauses ("Member States shall lay down the rules on penalties") → duty with flag `sanction`.
- When unsure, include the row with confidence low rather than leave it out; say why in notes.
