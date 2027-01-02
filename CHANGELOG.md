# Changelog

What changed in each version of `semantic-agent`, for people who use it. The newest version comes
first. "Unreleased" holds what the next version will bring: it is in the code on GitHub, and not
yet in a version that is installed from PyPI.

A version has up to three parts: **Added** for what is new, **Changed** for what works differently
than before, and **Fixed** for a fault that was put right.

## Unreleased

### Changed

- The licence file is called `LICENSE`, so that GitHub recognises the licence. It was
  `LICENSE-2.0.txt`; its text is the same.
- A file that holds a private key is no longer refused whole by `read_file` and
  `read_outside_file`. The assistant reads it with `[private key: not shown]` in place of the
  key; the further lines of the key are empty, so line numbers stay right. If a key has no
  `-----END` line, the rest of the file is not shown either. Files known by their name or
  place, such as `id_rsa` or a name ending in `.pem`, are refused as before.

### Fixed

- `semantic-agent add` refused every ontology file in OWL/XML, functional syntax, Manchester
  syntax or OBO that says that classes are disjoint. The error was
  `cannot convert FILE to RDF: 'pyhornedowl.model.DisjointClasses' object has no attribute 'first'`.
  It happened in every install of 0.1.0b1 and 0.1.0b2. Such a file is read again. Files in
  RDF/XML, Turtle, N-Triples and JSON-LD were not affected.
- In a chat in auto mode, the assistant could accept a proposal by itself after you left its
  question with Ctrl-C. You are asked again now, as after a no.
- In a chat in auto mode, a no to starting or stopping several endpoints at once did not hold
  for one of them alone: the assistant could then start or stop it by itself. You are asked
  again now.
- A proposal, a note or a reply written by a model could hold control codes of the terminal,
  and so hide part of what you were asked to accept. The chat now shows such characters in a
  visible form, such as `\x1b`.
- An API key that ended in a stray character, such as the line break of a `.env` file from
  Windows, was written whole to the screen and the log by `--debug`, and without `--debug` the
  message was "is the server running?". Such a key now works. A key that cannot be sent at all
  is refused with a message that names its variable and never shows the key.
- With `ANTHROPIC_API_KEY` set in the shell, the model `claude-code` used that key, and its
  account was billed, instead of the plan you are signed in to in Claude Code. The key is no
  longer handed to the `claude` program, and a line says so when a chat or a run starts.
- The assistant could read a private key that stands in the middle of a line, such as the
  `private_key` of a Google service-account file in JSON, or a key indented in a YAML file. A
  private key is not shown to a model now, wherever in a file it stands.
- A query on the memory could get a `SERVICE` past the check, so that the endpoint's server
  sent a request to another address: the check and the server read a `\u` escape, and a
  carriage return after a comment, differently. The text of the query is now looked at as
  well: the word SERVICE before an address or a variable, followed by `{`, is refused
  wherever it stands, also inside a text or a comment.
- With `http_proxy` set in the shell, the tool sent its requests for its own endpoint to the
  proxy, although that server is on this machine: the ontology, the memory and every query.
  Where the proxy could not reach it, `endpoint up` ended with "did not answer within 15s
  during start-up". These requests now go straight to this machine, whatever proxy is set.
- With a proxy set in the shell (`http_proxy` or `all_proxy`), the conversation with a model
  that is served on this machine, such as `base_url = "http://localhost:8000/v1"`, was sent to
  the proxy. A model whose address is on this machine (`localhost`, `127.x.x.x`, `::1`,
  `0.0.0.0`, `::`) is now reached straight. A model at another address uses the proxy as
  before.
- When the tool saved a file that was there already, the file lost its permissions: a
  settings file set to `600` could be read by others after `/save`. A file whose name was a
  link was replaced by an ordinary file, and the file the link led to kept its old text. A
  saved file now keeps its permissions, and a link stays a link: the file it leads to gets
  the new text.
- `edit_file` on a name that is a link asked you about the file the link leads to, and then
  replaced the link and left that file as it was. It now changes the file you were asked
  about. A script that `edit_file` changes can still be run afterwards.
- The commands outside a chat, such as `proposal show`, `block show` and `describe`, printed
  control codes of the terminal as they are, so a note written by a model, or a label of an
  ontology file, could hide part of what you read. At a terminal every command now shows
  such characters in a visible form, such as `\x1b`, as the chat does; so does a command
  typed after `/` in a chat. What is sent into a file or to another program is left as it
  is.

## 0.1.0b2 (21 December 2026)

The tool itself is the same as in 0.1.0b1.

### Added

- The tool is on PyPI: `uv tool install "semantic-agent[anthropic,openai,mcp]"` installs it.
- A documentation site that shows the README and the manual:
  <https://semantic-agent.github.io/Semantic-Agent/>.
- A licence: Apache-2.0. Its text is in `LICENSE-2.0.txt`.

## 0.1.0b1 (16 December 2026)

The first public version. What it can do is in the [README](README.md), and every command with
its options is in the [manual](MANUAL.md).
