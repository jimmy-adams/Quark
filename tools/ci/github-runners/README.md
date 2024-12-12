# Managing Github Actions Runners

This script is used to manage Github Actions Runners running status on host machines.

`github_runners.json` contains information of all supported servers and their respective runners.
One server can have multiple runners.
Each runner name is expected to have the following name pattern: HOSTNAME-RUNNER_ID, where RUNNER_ID >= 1.
To add/remove support to different servers or runner instances, the JSON must be updated accordingly.

The JSON schema is:

```text
{
    server_name1: {
        runner_name1: {
            account: str,
            runner_path: str
        },
        runner_name2: {
            account: str,
            runner_path: str
        }
    },
    server_name2:
        ...
    ...
}
```

The Github Actions Runner must be configured to run with the CI account used by this script, otherwise the script will
not work due to permission issues/user mismatch.

## Requirements

Each runner and user must meet some conditions to use this script.

### Runner requirements

Each of server must have an CI account dedicated for running the actions runners.
Quark project uses `z1aieinfra` account, but `z1aiebuild` is also allowed until the migration is completed.

The Runner servers must have `sudoers` configured for the CI account to execute the Github Actions Runner script
(aka svc.sh) for **each runner instance**. That is, if a server, say `xcomx300-1`, has 4 runners enabled,
there must exist a `sudoers` entry for each runner, as shown below:

```bash
cat /etc/sudoers.d/99-ghe-runners
z1aieinfra ALL=(root) NOPASSWD: /scratch/actions-runner-1/svc.sh
z1aieinfra ALL=(root) NOPASSWD: /scratch/actions-runner-2/svc.sh
z1aieinfra ALL=(root) NOPASSWD: /scratch/actions-runner-3/svc.sh
z1aieinfra ALL=(root) NOPASSWD: /scratch/actions-runner-4/svc.sh
```

### User requirements

The users that wish to manage the Github Action runners must have SSH keys installed
to the CI user account on the runner server.

```bash
ssh-copy-id -i ~/.ssh/id_rsa z1aieinfra@xcomx300-1
```

This can also be accomplished by pasting the content of user's SSH public key into `${HOME}/.ssh/authorized_keys` file.

User must also have python 3 installed (native on OS, conda or venv) with specific modules installed:

```bash
pip install -r ./requirements.txt
```

## Usage

```python

# List all supported servers
python update_github_runners_status.py --list-servers

# List all supported runners in all servers
python update_github_runners_status.py --list-runners

# Get Github Actions Runner status
python update_github_runners_status.py --get-status --server xcomx300-1 --runners xcomx300-1-1,xcomx300-1-2

# Set Github Actions Runner status to online for all runners of a server
python update_github_runners_status.py --set-status online --server xcomx300-1

# Set Github Actions Runner status to online for a specific runner of a server
python update_github_runners_status.py --set-status online --server xcomx300-1 --runners xcomx300-1-4

# Set Github Actions Runner status to offline for all runners of a server
python update_github_runners_status.py --set-status offline --server xcomx300-1

# Set Github Actions Runner status to online for a specific runner of a server
python update_github_runners_status.py --set-status offline --server xcomx300-1 --runners xcomx300-1-4
```

## Troubleshooting

### Custom LDAP sudo

Error message:

```bash
$ python update_github_runners_status.py --get-status --server xcosdaem496
Getting status for z1aieinfra@xcosdaem496:/scratch/actions-runner-1...
sudo: no tty present and no askpass program specified
Sorry, try again.
sudo: no tty present and no askpass program specified
Sorry, try again.
sudo: no tty present and no askpass program specified
Sorry, try again.
sudo: 3 incorrect password attempts

Failed.
```

Some AMD servers replaces the native `sudo` program by a symbolic link to a
LDAP sudo (e.g. `/tools/xgs/bin/sudo`).

As a consequence, trying to run `sudo /scratch/actions-runner-1/svc.sh` will
always require password as the correct sudo is not used.

To fix this, reinstall sudo (e.g. `sudo apt install -y --reinstall sudo`) and, optionally,
create a symbolic link to `/usr/bin/sudo_ldap` or similar
(e.g., `sudo ln -s /tools/xgs/bin/sudo /usr/bin/sudo_ldap`).
