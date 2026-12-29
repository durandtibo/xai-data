# Security Policy

## Supported Versions

`xaidata` is at an early stage and is not published on PyPI yet, so security fixes are made on the
`main` branch only. Once it is published, security fixes will only be released for the latest minor
version. Older versions will not be patched, so please upgrade before reporting an issue.

## Reporting a Vulnerability

The `xaidata` team takes security bugs seriously. We appreciate your efforts to responsibly disclose
your findings.

### Where to Report

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report security vulnerabilities privately using
[GitHub Security Advisories](https://github.com/durandtibo/xai-tabular-data/security/advisories/new).

### What to Expect

- We will acknowledge receipt of your report within **5 business days**.
- We will provide an initial assessment (including whether the report is accepted, and an
  estimated timeline for a fix) within **10 business days** of acknowledgment.

### What to Include

Please include the following information in your report:

- Type of issue (e.g., denial of service via crafted input, arbitrary code execution, information
  disclosure, etc.)
- Full paths of source file(s) related to the manifestation of the issue
- The location of the affected source code (tag/branch/commit or direct URL)
- Any special configuration required to reproduce the issue
- Step-by-step instructions to reproduce the issue
- Proof-of-concept or exploit code (if possible)
- Impact of the issue, including how an attacker might exploit the issue

This information will help us triage your report more quickly.

### Security Update Policy

- Security updates will be released as soon as possible
- Security updates will be clearly marked in release notes
- We will notify users through GitHub releases and other appropriate channels

## Known Security Considerations

`xaidata` downloads datasets from third-party hosts, reads them and saves them on the disk:

- **Downloads are checked against a SHA-256 digest**: a file that does not have the digest declared
  by its dataset is not saved or read. This shows that the file is the expected one, not that the
  host or the content of the file is trustworthy.
- **The cached Parquet file is not authenticated**: loading a dataset checks that its Parquet file
  matches the declaration of the dataset (for example its columns and types), not that its content
  is unchanged. Someone who can write to the data directory (`data_dir` or `XAI_DATA_DIR`) can
  alter the data without being detected, or replace the file with a crafted one. **Use a data
  directory that only trusted users can write to.** If in doubt, build the file again with
  `force=True`.
- **Custom datasets run code**: a subclass of `BaseDataset` chooses the URLs that are downloaded
  (including `file://` URLs, which read local files) and implements `read`, which is arbitrary
  Python code. **Only use dataset classes from a source you trust**, and do not build a
  `RemoteFile` or call `download_file` with a URL that comes from untrusted input.
- **Resource exhaustion**: there is no limit on the size of a downloaded file, or of the data once
  decompressed and loaded in memory. Do not use a custom dataset whose files you do not trust.
- **Sensitive data in logs and errors**: the user information and the query of a URL are hidden in
  the logs and error messages of a download, but the rest of the URL and the local paths are not.
  Summaries show statistics of the data (for example minimum and maximum values), and an error
  raised by a custom `read` can show values of the data. Do not put secrets in the path of a URL,
  and review the output before you share it for a private dataset.
