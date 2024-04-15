## Pre-commit linting hooks
Install pre-commit
```bash
pip install pre-commit
```

Use ```pre-commit --version``` to show pre-commit version
```
$ pre-commit --version
pre-commit 3.7.0
```

Run ```pre-commit install``` to set up the git hook scripts
```
$ pre-commit install
pre-commit installed at .git/hooks/pre-commit
```

After git hooks are configured, these hooks will automatically run checks set in [.pre-commit-config.yaml](.pre-commit-config.yaml) when you use ```git commit```.

In addition, you can also run the checks manually through ```pre-commit run```
```bash
pre-commit run --all-files
```
It's **strongly recommended** to run the hooks against all of the files when adding new hooks.

For more advanced usage and pre-commit configuration please refer to [pre-commit](https://pre-commit.com/)
