# Mini-RAG QA Preview

This report previews the sample KB results and the three generated replacement KB fixtures used to stress-test filename independence, retrieval, answer grounding, and deterministic evaluation.

## Sample KB Results

### Sample KB Documents
#### Password reset and account recovery
- File: `article_01.txt`
- Section: Login help

```text
If a user forgets their password, they can request a reset email from the login page.
Reset links expire after 30 minutes.
For security reasons, support agents cannot see or manually reveal user passwords.
If two-factor authentication is enabled and the user lost access to their authenticator app, backup codes can be used.
If backup codes are unavailable, the user must complete identity verification before 2FA can be reset.
```

#### Cash withdrawal processing
- File: `article_02.txt`
- Section: Payments

```text
Withdrawal requests submitted before 17:00 UTC are usually reviewed on the same business day.
Bank withdrawals may take 1 to 3 business days after approval.
E-wallet withdrawals are typically processed within 4 hours after approval.
If an account is under compliance review, withdrawals remain pending until the review is completed.
Users can check the withdrawal status from the cashier history page.
```

#### Document verification requirements
- File: `article_03.txt`
- Section: Verification

```text
Proof of identity documents must be valid and unexpired.
Proof of address documents must show the user's full name, address, and issue date.
Utility bills older than 6 months are not accepted.
Bank statements older than 3 months are not accepted.
Images must be clear, uncropped, and readable.
```

#### Demo account behaviour
- File: `article_04.txt`
- Section: Trading

```text
Demo accounts use virtual funds and do not reflect real-market execution exactly.
Prices may be delayed in some environments.
Demo profit cannot be withdrawn.
Users should switch to a real account to trade with real funds.
```

### Sample Query / Answer Sheet

| ID | Retrieval | Label | Correct | Question | Expected point | Answer | Citations |
|---|---|---|---|---|---|---|---|
| Q1 | hit | grounded_answer | YES | I requested a bank withdrawal yesterday. How long can it take after approval? | Bank withdrawals may take 1 to 3 business days after approval | Bank withdrawals may take 1 to 3 business days after approval. [Cash withdrawal processing §chunk_1] | [Cash withdrawal processing §chunk_1] |
| Q2 | hit | grounded_answer | YES | My reset link is not working after an hour. Is that expected? | Reset links expire after 30 minutes | Reset links expire after 30 minutes. [Password reset and account recovery §chunk_4] | [Password reset and account recovery §chunk_4] |
| Q3 | hit | grounded_answer | YES | Can support tell me what my password currently is? | Support agents cannot see or manually reveal user passwords | For security reasons, support agents cannot see or manually reveal user passwords. [Password reset and account recovery §chunk_4] | [Password reset and account recovery §chunk_4] |
| Q4 | hit | grounded_answer | YES | Will a utility bill from 8 months ago work for proof of address? | Utility bills older than 6 months are not accepted | Utility bills older than 6 months are not accepted. [Document verification requirements §chunk_3] | [Document verification requirements §chunk_3] |
| Q5 | hit | grounded_answer | YES | Can I withdraw profit made on a demo account? | Demo profit cannot be withdrawn | Demo profit cannot be withdrawn. [Demo account behaviour §chunk_2] | [Demo account behaviour §chunk_2] |

Sample summary: top3_hit_rate=1.0, hits=5/5, partial_hits=0, misses=0.

## Generated Replacement KB Results

### Fixture: `ecommerce_support`

#### Generated KB Documents
##### Account deletion and privacy requests
- File: `privacy_delete.txt`
- Section: Privacy

```text
Account deletion requests are completed within 14 days after identity confirmation.
Users may download their order history before deleting the account.
Some transaction records may be retained where legally required.
Marketing email preferences can be changed without deleting the account.
```

##### Returns and refund policy
- File: `returns_random_name.txt`
- Section: Orders

```text
Items can be returned within 30 days of delivery if they are unused and in original packaging.
Refunds are issued to the original payment method within 5 to 7 business days after the return is approved.
Final sale items cannot be returned unless they arrive damaged.
Customers must include the return authorization number inside the package.
```

##### Shipping timelines and address changes
- File: `ship_77.txt`
- Section: Delivery

```text
Standard delivery takes 3 to 5 business days after dispatch.
Express delivery takes 1 to 2 business days after dispatch.
Delivery addresses cannot be changed after an order has been dispatched.
Carrier delays may add extra time during severe weather or holiday periods.
```

##### Product warranty coverage
- File: `warranty_notes.txt`
- Section: Warranty

```text
The product warranty covers manufacturing defects for 12 months from the purchase date.
The warranty does not cover accidental damage, liquid damage, or normal wear and tear.
Customers need the order receipt to request warranty service.
Replacement products inherit the remaining warranty period from the original item.
```

#### Query / Answer Sheet

| ID | Retrieval | Label | Correct | Question | Expected point | Answer | Citations |
|---|---|---|---|---|---|---|---|
| E1 | hit | grounded_answer | YES | Can I return headphones after 20 days if they are unused? | Items can be returned within 30 days of delivery if they are unused and in original packaging | Items can be returned within 30 days of delivery if they are unused and in original packaging. [Returns and refund policy §chunk_3] | [Returns and refund policy §chunk_3] |
| E2 | hit | grounded_answer | YES | How long does standard delivery take after dispatch? | Standard delivery takes 3 to 5 business days after dispatch | Standard delivery takes 3 to 5 business days after dispatch. [Shipping timelines and address changes §chunk_4] | [Shipping timelines and address changes §chunk_4] |
| E3 | hit | grounded_answer | YES | Does the warranty cover accidental liquid damage? | The warranty does not cover accidental damage, liquid damage, or normal wear and tear | The warranty does not cover accidental damage, liquid damage, or normal wear and tear. [Product warranty coverage §chunk_2] | [Product warranty coverage §chunk_2] |
| E4 | hit | grounded_answer | YES | How long does account deletion take after identity confirmation? | Account deletion requests are completed within 14 days after identity confirmation | Account deletion requests are completed within 14 days after identity confirmation. [Account deletion and privacy requests §chunk_1] | [Account deletion and privacy requests §chunk_1] |
| E5 | hit | grounded_answer | YES | Can the delivery address be changed after dispatch? | Delivery addresses cannot be changed after an order has been dispatched | Delivery addresses cannot be changed after an order has been dispatched. [Shipping timelines and address changes §chunk_4] | [Shipping timelines and address changes §chunk_4] |

Fixture summary: top3_hit_rate=1.0, hits=5/5, partial_hits=0, misses=0.

### Fixture: `hr_policies`

#### Generated KB Documents
##### Laptop and equipment replacement
- File: `memo_equipment.txt`
- Section: IT support

```text
Company laptops are eligible for replacement after 3 years of assigned use.
Lost equipment must be reported to IT support within 24 hours.
Damaged equipment should not be repaired by employees directly.
Accessories such as keyboards and mice can be requested through the IT portal.
```

##### Annual leave rules
- File: `policy_alpha.txt`
- Section: Time off

```text
Full-time employees receive 20 days of annual leave each calendar year.
Leave requests should be submitted at least 5 business days before the planned absence.
Unused annual leave can be carried forward for up to 10 days into the next year.
Managers approve leave based on staffing needs and project coverage.
```

##### Expense reimbursement process
- File: `x_expense_notes.txt`
- Section: Finance

```text
Expense claims must be submitted within 45 days of the purchase date.
Receipts are required for all expenses above 25 dollars.
Approved reimbursements are paid in the next regular payroll cycle.
Alcohol purchases are not reimbursable under the standard policy.
```

##### Payroll schedule and corrections
- File: `zz_payroll.txt`
- Section: Compensation

```text
Salaries are paid on the last business day of each month.
Payroll correction requests must be submitted within 10 business days of receiving the payslip.
Tax forms are available in the employee portal by the end of January.
Bank account changes must be entered before the payroll cutoff date.
```

#### Query / Answer Sheet

| ID | Retrieval | Label | Correct | Question | Expected point | Answer | Citations |
|---|---|---|---|---|---|---|---|
| H1 | hit | grounded_answer | YES | How many annual leave days do full-time employees receive each year? | Full-time employees receive 20 days of annual leave each calendar year | Full-time employees receive 20 days of annual leave each calendar year. [Annual leave rules §chunk_1] | [Annual leave rules §chunk_1] |
| H2 | hit | grounded_answer | YES | How long do I have to submit an expense claim after purchase? | Expense claims must be submitted within 45 days of the purchase date | Expense claims must be submitted within 45 days of the purchase date. [Expense reimbursement process §chunk_2] | [Expense reimbursement process §chunk_2] |
| H3 | hit | grounded_answer | YES | When can a company laptop be replaced? | Company laptops are eligible for replacement after 3 years of assigned use | Company laptops are eligible for replacement after 3 years of assigned use. [Laptop and equipment replacement §chunk_3] | [Laptop and equipment replacement §chunk_3] |
| H4 | hit | grounded_answer | YES | When are salaries paid each month? | Salaries are paid on the last business day of each month | Salaries are paid on the last business day of each month. [Payroll schedule and corrections §chunk_4] | [Payroll schedule and corrections §chunk_4] |
| H5 | hit | grounded_answer | YES | Do receipts matter for expenses above 25 dollars? | Receipts are required for all expenses above 25 dollars | Receipts are required for all expenses above 25 dollars. [Expense reimbursement process §chunk_2] | [Expense reimbursement process §chunk_2] |

Fixture summary: top3_hit_rate=1.0, hits=5/5, partial_hits=0, misses=0.

### Fixture: `saas_admin_docs`

#### Generated KB Documents
##### Subscription cancellation and invoices
- File: `billing_cancel.txt`
- Section: Billing

```text
A subscription can be cancelled from the billing page by a workspace owner.
Cancellation takes effect at the end of the current billing period.
Invoices remain available for download after cancellation.
Refunds are not automatic and must be reviewed by the billing team.
```

##### Data export limits
- File: `export_long_name_77.txt`
- Section: Data management

```text
Project data exports include records, comments, and attachment metadata.
Exports larger than 2 GB are split into multiple download files.
Export links expire after 7 days.
Only workspace owners and admins can start a full workspace export.
```

##### User roles and permissions
- File: `roles_misc.txt`
- Section: Administration

```text
Workspace owners can invite users, remove users, and change billing settings.
Admins can manage users and configure integrations but cannot change billing settings.
Members can access projects they are assigned to but cannot manage workspace users.
Read-only users can view project data but cannot edit records.
```

##### Audit log retention
- File: `security_audit.txt`
- Section: Security

```text
Audit logs are retained for 180 days on the standard plan.
Enterprise customers may request extended audit log retention.
Audit logs include sign-in events, role changes, integration changes, and export activity.
Deleted user names may be anonymized in older audit log entries.
```

##### Single sign-on configuration
- File: `sso_setup.txt`
- Section: Identity

```text
Single sign-on can be enabled by adding the identity provider metadata URL in Admin Settings.
SAML certificates must be valid and not expired.
After SSO is enabled, users must sign in with the company identity provider.
Emergency admin access remains available through backup administrator accounts.
```

#### Query / Answer Sheet

| ID | Retrieval | Label | Correct | Question | Expected point | Answer | Citations |
|---|---|---|---|---|---|---|---|
| S1 | hit | grounded_answer | YES | Where do I enable single sign-on with the identity provider metadata URL? | Single sign-on can be enabled by adding the identity provider metadata URL in Admin Settings | Single sign-on can be enabled by adding the identity provider metadata URL in Admin Settings. [Single sign-on configuration §chunk_3] | [Single sign-on configuration §chunk_3] |
| S2 | hit | grounded_answer | YES | Can an admin change billing settings? | Admins can manage users and configure integrations but cannot change billing settings | Admins can manage users and configure integrations but cannot change billing settings. [User roles and permissions §chunk_5] | [User roles and permissions §chunk_5] |
| S3 | hit | grounded_answer | YES | When does cancellation take effect? | Cancellation takes effect at the end of the current billing period | Cancellation takes effect at the end of the current billing period. [Subscription cancellation and invoices §chunk_4] | [Subscription cancellation and invoices §chunk_4] |
| S4 | hit | grounded_answer | YES | How long are standard plan audit logs retained? | Audit logs are retained for 180 days on the standard plan | Audit logs are retained for 180 days on the standard plan. [Audit log retention §chunk_1] | [Audit log retention §chunk_1] |
| S5 | hit | grounded_answer | YES | How long do export links remain available? | Export links expire after 7 days | Export links expire after 7 days. [Data export limits §chunk_2] | [Data export limits §chunk_2] |

Fixture summary: top3_hit_rate=1.0, hits=5/5, partial_hits=0, misses=0.

## Overall Preview Summary

Correct grounded answers: 20/20 across sample and generated fixtures.
