# Release protocol

How to put a new version of `xtclib` on PyPI, so that `pip install xtclib` works straight away on macOS and Linux without a compiler.

## The idea

`xtclib` contains compiled C code, so it needs a separate prebuilt file (a "wheel") for every combination of operating system, processor, and Python version. `uv build` only makes one for the computer you run it on, and those often don't work on other people's computers.

So, we get GitHub to do it. When you push a version tag, GitHub builds all the wheels on its own macOS and Linux machines, tests them, and then bundles them for you to download. The exception is the Apple Silicon wheels, which GitHub builds but doesn't test, so you do that on your own Mac. You then upload that bundle to PyPI yourself. **Nothing gets published until you run `uv publish`.**

## Making a release

In all of these, replace `X.Y.Z` with the new version number (e.g. `0.1.4`).

### 1. Get the code ready

Make sure the tests pass, and that `CHANGELOG.md` has an entry for the new version. Then commit everything and push it:

```bash
pytest
git push origin main
```

You don't need to set the version number anywhere, because it comes from the git tag.

### 2. Do a trial run (optional, but a good idea)

1. Go to the [Build wheels page](https://github.com/holehouse-lab/xtclib/actions/workflows/wheels.yml). You can also get there from the repo on GitHub by clicking the **Actions** tab, and then **Build wheels** on the left.
2. Click **Run workflow** on the right, and then the green **Run workflow** button.
3. Wait for it to finish. A green tick means that every wheel was built, and that all of them except the Apple Silicon ones passed the tests.

This builds everything without making a release. It's worth doing because a mistake is easier to fix before there's a tag.

### 3. Push the version tag

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

The `v` at the start matters, because that's what tells GitHub to start building.

### 4. Download the finished files

GitHub keeps the files from each build on that build's own page, in a zip file called `pypi-files`. To get it:

1. Make sure you're signed in to GitHub; otherwise, you can't download it.
2. Go to the [Build wheels page](https://github.com/holehouse-lab/xtclib/actions/workflows/wheels.yml), which lists every build. Find the one with your tag (`vX.Y.Z`) next to it, and wait for its green tick.
3. Click on the name of that build to open its page.
4. Make sure you're on the build's **Summary** page, which is the top item in the menu on the left. The other pages (the individual jobs, and **Workflow file**) don't show the files.
5. Scroll down to the **Artifacts** section at the bottom. "Artifacts" is just GitHub's name for the files that a build made.
6. Click **pypi-files**. Your browser downloads `pypi-files.zip`.

You'll see some others called `build-...` in the same list. Ignore those, because `pypi-files` already has everything in it.

Then unzip it:

```bash
cd ~/Downloads
unzip pypi-files.zip -d pypi-files
ls pypi-files
```

(Safari sometimes unzips it for you. If there's already a `pypi-files` folder, skip the `unzip` line.)

There should be 29 files, and they should all have the right version number: 28 ending in `.whl` (7 Python versions, on 2 operating systems, with 2 types of processor) and 1 ending in `.tar.gz` (the source code).

### 5. Test the Apple Silicon version

GitHub often runs out of Apple Silicon machines, so we build those wheels on an Intel Mac, which can't run them. That means you need to test them on an Apple Silicon Mac before you upload anything:

```bash
# install the new wheel somewhere clean
cd ~/Downloads
uv venv /tmp/xtclib_test
uv pip install --python /tmp/xtclib_test/bin/python --find-links pypi-files --only-binary xtclib "xtclib==X.Y.Z" pytest

# test the wheel, and not the source code
cd /path/to/your/copy/of/xtclib
/tmp/xtclib_test/bin/pytest -o pythonpath= tests
```

This tests one version of Python. To try another, add e.g. `--python 3.10` to the `uv venv` line.

### 6. Upload them to PyPI

```bash
cd ~/Downloads
uv publish --dry-run pypi-files/*   # checks the files, but doesn't upload anything
uv publish pypi-files/*             # the real thing
```

If it asks you to log in, the username is `__token__` and the password is your PyPI API token.

- **You can't undo this.** PyPI never lets you upload the same version twice, even if you delete it, so any fix needs a new version number.
- **Always include `pypi-files/*`.** On its own, `uv publish` uploads whatever's in the `dist` folder, which is usually old builds from your own computer.

### 7. Check that it worked

Install it somewhere clean. `--only-binary` makes this fail if there isn't a prebuilt version for your computer, instead of quietly building one from source.

```bash
cd /tmp   # don't run this from the xtclib folder, or Python uses the source code there instead
uv venv /tmp/xtclib_check
uv pip install --python /tmp/xtclib_check/bin/python --only-binary xtclib "xtclib==X.Y.Z"
/tmp/xtclib_check/bin/python -c "import xtclib; print(xtclib.__version__)"
```

If it can't find the new version, wait a minute and try again with `--refresh` added to the `uv pip install` line.

## If something goes wrong

**A job was "not acquired by Runner", or mentions "capacity constraints".** This isn't a problem with the code. GitHub couldn't find a free machine, so the job never started (it's usually one of the macOS ones). Open the build and click **Re-run jobs** at the top right, and then **Re-run failed jobs**. The jobs that already passed are kept, and you don't need to change the tag.

**The build has a red cross for any other reason.** Click on it, and then on the job that failed, to see the error. Nothing has been published, so you can fix it, push the fix, and move the tag to the new commit:

```bash
git tag -d vX.Y.Z                # delete the tag on your computer
git push origin --delete vX.Y.Z  # delete the tag on GitHub
git tag vX.Y.Z
git push origin vX.Y.Z
```

Only do this if you haven't uploaded that version to PyPI yet. If you have, use a new version number.

**You published a broken version.** Release a fixed one with a new version number, then "yank" the broken one from the project's page on PyPI. That stops new installs from picking it up, but doesn't break anything for people who asked for that exact version.

**There's no `pypi-files` in the list.** Either the build hasn't finished, or part of it failed. GitHub also deletes these files after a while (90 days by default). If they're gone, open the build and click **Re-run all jobs**.

## Using this for another package

You need three things, and you can copy all of them from here:

1. **The workflow**, `.github/workflows/wheels.yml`. This tells GitHub what to build and when, and nothing in it is specific to `xtclib`.
2. **The build settings**, in the `[tool.cibuildwheel]` section of `pyproject.toml`. These set which platforms to skip and how to test each wheel. The Python versions come from `requires-python`.
3. **A version number that comes from the git tag**. Here that's the `[tool.versioningit]` sections of `pyproject.toml`.

This is only needed for packages with compiled code (C, C++, Cython and so on). If a package is pure Python then one wheel works everywhere, so `uv build` and `uv publish` are all you need.
