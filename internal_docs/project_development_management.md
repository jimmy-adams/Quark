## **Quark Project Development Management Process**

### **1. Requirement Gathering**

- **Define project goals and main tasks**: Identify the core objectives of the project and list the main features and modules to be implemented.
- **Create issue**: For each feature, bug, or task, create a GitHub issue with detailed descriptions, priorities, and appropriate labels (e.g., `bug`, `enhancement`, `documentation`, `feature`, `module`, etc.). All issues must have the Project field filled out, with the initial status set to `backlog`.
- **Handling large or external tasks**: For large tasks such as features or tasks converted from JIRA, break them down into smaller, manageable issues for clearer project management. External tasks should be verified for necessity. The assigned person or delivery owner should create corresponding issues, apply relevant labels (e.g., `customer support`), link to the original JIRA task, and assign the issue to the appropriate Quark project.

---

### **2. Development Phase**

- **backlog → todo**: When an issue is ready to be worked on, change its status from `backlog` to `todo` to indicate that it is prioritized for the next development cycle.
- **todo → in progress**: When a developer starts working on an issue, create a corresponding development branch and change its status to `in progress`.
- **in progress → code review**: Once development is complete, submit a Pull Request (PR) for review, linking it to the corresponding issue using `closes #issue_number` or `related to #issue_number`. Update the status to `code review`.
- **code review → done**: After the PR is merged and the code is successfully integrated into the main branch, update the issue's status to `done`.

---

### **3. Status Transition Conditions**

- **Switch to `on Hold`**: If a task is interrupted due to higher-priority work, update its status to `on Hold` and document the reason. After completing the higher-priority task, switch the issue back to `in progress`.
- **Switch to `waiting for feedback`**: If a task is blocked while waiting for external or internal feedback, update its status to `waiting for feedback`. Once feedback is received, switch the issue back to `in progress`.

---

<!--
## License
Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
