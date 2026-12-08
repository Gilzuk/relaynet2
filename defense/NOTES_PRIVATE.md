# Speaker notes are private

Since 2026-12-08 the defense speaker notes are kept in the private repository
`Gilzuk/relaynet2-defense-notes`, not here. Paths there mirror this repository; to work with the
teleprompter, video or deck scripts, clone it and copy its `defense/` tree over this one:

    git clone https://github.com/Gilzuk/relaynet2-defense-notes ../relaynet2-defense-notes
    cp -r ../relaynet2-defense-notes/defense/. defense/

The copied files are git-ignored here. Edit and commit them in the private repository.

Moved: `teleprompter/notes.json`, `notes/notes_split.json`, `notes/speaker_notes_{he,en}.pdf`,
`speaker_notes_he.md`, `speaker_notes_validation.md`, `video/notes*.json`, `pptx/slides*.json`.
Earlier commits of this public repository still contain them.
