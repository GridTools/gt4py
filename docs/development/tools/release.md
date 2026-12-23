# Releasing Process

This document describes the process of releasing new versions of GT4Py.

Currently, GT4Py releases are published in PyPI (and TestPyPI) and also as commit tags in the main GitHub repository. To create a new release you should:

1. Make sure all the expected changes (new features, bug fixes, documentation changes, etc.) are already included in the `main` public branch.

2. Update the [CHANGELOG.md](../../../CHANGELOG.md) file to document the changes included in the new release. Note that this step becomes much simpler when commit messages follow the [Conventional Commits][conventional-commits] convention as encouraged in the [Pull Requests (PRs) and Merge Guidelines](../../../CONTRIBUTING.md#pull-requests-prs-and-merge-guidelines) section of the contributing guidelines.

3. Update the default fallback version used by `version-in-git` when `git` version information is not available at build or run-time.

   ```bash
   ./scripts/run update package-version {M}.{m}.{p}  # e.g. 1.2.3
   ```

4. Commit the changes on a branch `releasing_v{M}.{m}.{p}` and open a PR to `main` titled `Releasing v{M}.{m}.{p}` (PR Agent skips PRs with this title). Wait for it to be merged.

5. On the GitHub website go to _Releases_ and _Create a new release_. Choose `v{M}.{m}.{p}` as tag and `main`, with the release PR merged, as target. Follow the style of the previous releases for the title (`GT4Py v{M}.{m}.{p}`) and description. Then _Publish release_.

6. Publishing the release will trigger a GitHub action to deploy to TestPyPI, and another one to build and publish the user documentation to GitHub Pages (see [documentation.md](documentation.md#publication)). Install the package from TestPyPi and do basic tests.

7. If tests are ok, manually trigger the deploy GitHub action selecting the release tag as target. This will publish the package to PyPI. Install the package and test if it works.

## PyPi and TestPyPi accounts

The account is called `gridtools`. Credentials can be found in the bitwarden of CSCS. For 2FA, the recovery keys are stored in bitwarden, too. In case a new developer should get access, the recovery keys can be used to setup the authentication app (for all developers who should have access).

<!-- Reference links -->

[conventional-commits]: https://www.conventionalcommits.org/en/v1.0.0/#summary
