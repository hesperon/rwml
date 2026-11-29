# Contributing to rwml

Thank you for helping. Bug reports, fixes, documentation and examples are welcome through issues and pull requests on
[github.com/hesperon/rwml](https://github.com/hesperon/rwml).

## Run the tests

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or any torch build for your machine
pip install -e ".[dev]"
pytest -q            # the default run; the slow paper reproductions and the bitexact checks are excluded
pytest -q -m slow    # the paper reproductions
pytest -q -m bitexact  # exact checks against outputs stored on the release machine (run there before a release)
```

The same default run runs on every push and pull request (Python 3.10, 3.11, 3.12).

## New methods

A new read-write method, or a change to the defaults of a confirmed one, enters the package only after a pre-registered
confirmation: the claim, the data, the comparison and the pass rule are written and committed before any fit, and the
test runs once on data never used to design the method (see the protocols in [docs/README.md](docs/README.md)). Until
then it can live in `rwml.experimental`, with no claim. Every method keeps a way to switch writing off, so it can be
compared with the same model without writing.

## Style

- Plain, short code; no new dependency without a reason in the pull request.
- Every public class and function has a docstring; results in texts are stated as error reductions with their scope.
- Add a test with every fix or feature; keep the default run fast.
- Note user-visible changes in `CHANGELOG.md`.
