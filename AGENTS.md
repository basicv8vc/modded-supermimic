## Tool & Shell Efficiency (Antigravity safety-monitor hygiene)

- Read files exclusively with `read_file` (using `StartLine`/`EndLine` for large files); never use `cat`, `head`, `tail`, `sed`, `awk`, or `python3` to inspect file contents.
- Avoid shell chaining/pipes/redirections (`|`, `&&`, `||`, `;`, `>`, `2>/dev/null`) on read-only checks. Issue parallel single-command `run_command` calls instead (e.g., separate `git status`, `git diff`, `git log -n 10`, `ls -la`, `du -sh`, `ps aux`).
- For workspace text search without pipes, prefer `grep -rn -m 30` (or `git ls-files` for file discovery) over `rg` or `find` when simple matching suffices.
