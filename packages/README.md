# FlowIntel placeholder packages

Names reserved for FlowIntel on both registries, prepared but **NOT PUBLISHED**:

| Registry | Names | Layout |
| --- | --- | --- |
| npm | `flowintel`, `flow-intel` | `npm/<name>/` (`package.json`, `index.js`, `README.md`) |
| PyPI | `flowintel`, `flow-intel` | `pypi/<name>/` (`pyproject.toml`, module, `README.md`) |

Publishing is intentionally held; do not run `npm publish` or `twine upload`
until release credentials and approval are configured.

Validation already available without credentials:

```sh
(cd packages/npm/flowintel && npm pack --dry-run)
(cd packages/npm/flow-intel && npm pack --dry-run)
python -m pip wheel --no-deps packages/pypi/flowintel -w packages/dist/pypi
python -m pip wheel --no-deps packages/pypi/flow-intel -w packages/dist/pypi
```
