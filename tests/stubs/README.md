Minimal stand-ins for the parts of Ballsdex core this package imports, so the tests run without a
Ballsdex checkout. They mirror field names and managers only; behaviour the tests rely on is noted
in each file. If a test passes here but the real thing breaks, the stub is the first suspect.
