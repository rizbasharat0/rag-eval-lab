# Data Retention and Backups

This policy covers how long Northwind keeps data and how it is backed up.

## Retention periods

Application logs are kept for 30 days in hot storage and 12 months in cold storage. Customer order records are retained for seven years to meet tax requirements. Support chat transcripts are deleted after 18 months.

## Backups

Primary PostgreSQL databases take a full snapshot every night at 02:00 and stream write-ahead logs continuously, which gives a recovery point objective of five minutes. Backups are copied to a second AWS region. The recovery time objective for the orders database is one hour.

## Restore drills

A restore drill runs every quarter: the team restores the latest backup into an isolated environment and verifies row counts and checksums. A drill that misses the recovery time objective opens a SEV3 incident.

## Deletion requests

When a customer asks for their account to be deleted, personal data must be erased within 30 days. Order records are anonymised rather than deleted so financial reports stay correct.
