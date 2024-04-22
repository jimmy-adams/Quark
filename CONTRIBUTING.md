## Pre-commit linting hooks
### Quick start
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

### Run checks manually
In addition, you can also run the checks manually through ```pre-commit run```
```bash
pre-commit run --all-files
```
It's **strongly recommended** to run the hooks against all of the files when adding new hooks.

### Temporarily disabling hooks
Use environment variable ```SKIP``` to skip execution of one or more hooks. You can pass a comma separated list of hook ids to ```SKIP``` to specify the hooks to skip.
```
$ SKIP=flake8,mypy git commit -m "My commit message"
```

For more advanced usage and pre-commit configuration please refer to [pre-commit](https://pre-commit.com/)

## License

Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
