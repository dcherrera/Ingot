# Security Policy

## Reporting a vulnerability

**Do not open a public issue for security vulnerabilities.**

Email **david@teamide.dev** with a description, steps to reproduce, the impact,
and a suggested fix if you have one. You will get an acknowledgement within 48
hours. Critical issues are aimed at a fix within 7 days. If you want credit in
the fix commit, say so and give the name to use.

## Scope

Ingot reads files it did not write. Security-relevant areas:

- **ingot/container/**: `.ingot` file parsing, directories, external references
- **ingot/codec/**: payload decoders (bounds on every table and run)
- **ingot/ingotts/**: IngotTS containers and the Zstandard frame decoder
- **ingot/core/**: safetensors and GGUF input parsing

## Supported versions

| Version | Supported |
|---------|-----------|
| main    | Yes       |
