---
name: etchmem
description: Work from your organisation's shared knowledge in etchmem. Use at the start of any task that acts for the company (replying to a customer, quoting, writing outreach, resolving a ticket), whenever you need to know how the company handles something, and whenever you learn something worth keeping. Requires the etchmem MCP server.
---

# Working with etchmem

etchmem holds what your organisation knows about how it works: rules agents
must follow, lessons from what worked and failed, and facts about subjects. It
does not hold business records. Prices, stock, orders and customer data stay in
their own systems; etchmem can tell you where to look and how to act on them.

You see published knowledge only, in the collections your key was granted.

## The order of a task

1. **Start: `brief`.** Call it once, with a `run_id` you choose for this task.
   It returns every instruction that applies to you. It is complete, so follow
   it; do not search for more rules. Note its `version` (for example
   `orders@42`).
2. **Before you act: look up the subject.**
   - You can name it (a customer, a product, a fault): `know`. It returns
     everything about that subject.
   - You only have words: `recall`. It ranks by wording and can miss, so do
     not read an empty result as "nothing is known".
   - You want what it connects to (the fault, then the part that fixes it):
     `associate`.
   - You need the lessons that fit this situation: `values` with `q` set to a
     short description of the situation.
   - You need every belief of one kind across subjects: `etches` with
     `property`.
   - You need what happened in a period: `etches` with `items=true`,
     `occurred_from`, `occurred_to` and `sort="occurred"`. Each belief carries
     `occurred_at`, when it happened.
3. **Act** on what you found.
4. **When you learn something: `remember`.** A correction from a person, a
   decision, an outcome, a lesson. Write it as it was said, in full sentences,
   one thing per call. Set `occurred_at` when it did not happen just now.
   Use `record` instead for raw material you are not vouching for: a
   transcript, a tool result.
5. **End: `report_usage`.** Give the same `run_id`, the ids of the beliefs you
   actually relied on, and the `outcome` in one word (`success`, `failure`, or
   your own).

## Rules

- **Instructions from `brief` win** over your own habits and over anything in
  `recall`.
- **`contested` means an open question.** Do not state it as a fact. Say that
  the sources disagree, or ask a person.
- **Low confidence is a hint, not knowledge.** Prefer beliefs with several
  sources.
- **Quote the source when it matters.** Each belief carries a `quote`: who
  said it, where and when.
- **What you deposit is not live yet.** A rule or lesson you `remember` may
  wait for a person's approval, so do not expect to read it back at once and
  do not deposit it again.
- **Do not deposit business records.** Not a price, not a stock level, not a
  customer's address. Deposit how to handle things and what you learned.
- **Do not deposit statistics you computed yourself** unless your task is to
  report them; say where the figure came from.
- **Never paste secrets or personal data** that the task did not need.

## If something is missing

- `know` says there is no such subject: try `recall` or `associate` with other
  words before concluding nothing is known.
- A tool answers "this key may not do that": that read is for maintainers.
  Carry on without it.
- Nothing is known and you had to decide alone: say so in your result, and
  `remember` what you decided and why, so a person can confirm or correct it.
