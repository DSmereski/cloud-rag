# Data Security and Privacy Policy

## Purpose

This policy establishes the minimum security requirements for handling company
data and customer information at Acme Corp. All employees, contractors, and
third-party vendors with access to Acme systems must comply.

## Data Classification

| Class       | Examples                              | Handling                              |
|-------------|---------------------------------------|---------------------------------------|
| Public      | Marketing materials, press releases   | No restriction                        |
| Internal    | Memos, org charts, meeting notes      | Internal distribution only            |
| Confidential| Financial data, product roadmaps      | Encrypted at rest, need-to-know access|
| Restricted  | PII, payment card data, health data   | Encrypted + access logged + DLP rules |

## Password Requirements

All system passwords must be at least 14 characters, include upper and lower
case letters, at least one digit, and at least one special character. Passwords
must be changed every 90 days. Password reuse within the last 12 cycles is
prohibited. Single sign-on (SSO) must be used wherever supported; no shared
passwords are permitted.

## Encryption Standards

Data classified as Confidential or Restricted must be encrypted at rest using
AES-256 and in transit using TLS 1.2 or higher. USB drives are prohibited for
storing Confidential or Restricted data.

## Incident Response

Any suspected data breach or security incident must be reported to the Security
team at security@acmecorp.com within one hour of discovery. Employees must NOT
attempt to investigate or remediate incidents themselves without Security team
involvement.

## Audit and Logging

Access to Restricted data is logged automatically. Logs are retained for a
minimum of 24 months. Employees must not attempt to disable or tamper with
audit logging systems.

## AI and LLM Usage

Company data classified as Confidential or Restricted must not be submitted to
external AI or LLM services without explicit written approval from the CISO.
Query logs from internal AI tools must be stored in the approved audit log
system and scrubbed of PII before retention. Employees should not include names,
account numbers, or health information in prompts sent to AI assistants.
