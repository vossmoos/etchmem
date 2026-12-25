# Example configuration

Everything etchmem needs to know about *your* setup lives in one folder,
outside the etchmem image:

```
config/
  ext/*.yaml          vocabulary: properties (with their kind), subject types, sources
  collections.yaml    saved views over the knowledge: scopes × kinds × properties
  agents.yaml         which agent reads which collections, and where it writes
  review.yaml         optional: who validates new and changed knowledge, per scope and kind
```

Copy this folder to `./config` (or point `ETCHMEM_CONFIG_DIR` at it), or put it
in a Git repository and set `ETCHMEM_CONFIG_REPO`. etchmem re-reads it when a
file changes; a change that does not validate is refused as a whole and the
last good configuration stays in force.

Check a change before you merge it:

    python -m app.cli validate ./config

Keys are never part of this folder. For each agent in `agents.yaml` set
`ETCHMEM_AGENT__<NAME>__KEY` in etchmem's environment (`python -m app.cli
keygen <name>` prints one).
