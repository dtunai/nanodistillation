# Releasing

The version is the git tag. Nothing in the source is edited to change it.

## A release

1. Move the entries under "Unreleased" in `CHANGELOG.md` to a heading for the new version, and commit.
2. Tag that commit and push the tag:

   ```
   git tag v0.1.0
   git push origin v0.1.0
   ```

The `Release` workflow then runs the tests on every supported Python, builds the wheel and the source archive, checks
that their names carry the tag's version, and creates the GitHub release with both files and generated notes. A tag
such as `v0.2.0rc1`, `v0.2.0a1` or `v0.2.0b1` is marked as a pre-release.

To try the workflow without publishing, start it by hand (Actions, Release, Run workflow): it tests and builds only.

## Which number

- `0.x.y` while the API is still moving: a new `x` may break it, a new `y` does not.
- From `1.0.0`: a new major version for breaking changes, a new minor one for features, a patch for fixes.
- Between tags a build is a development version of the next one, for example `0.1.1.dev3+g1a2b3c4`.

## PyPI

Publishing to PyPI is off until it is set up once:

1. On pypi.org, add a trusted publisher for the project `nanodistillation`: owner `dtunai`, repository
   `nanodistillation`, workflow `release.yml`, environment `pypi`.
2. In the repository's settings, create the environment `pypi` and the variable `PUBLISH_TO_PYPI` with the value `true`.

From then on every tag also uploads to PyPI, without a stored token.
