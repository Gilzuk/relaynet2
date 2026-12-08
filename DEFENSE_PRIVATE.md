# Defense material is private

Since 2026-12-08 the whole `defense/` folder (deck, speaker notes, examiner Q&A, teleprompter,
narrated-video tools and narration, recorded talks) is kept in the private repository
`Gilzuk/relaynet2-defense-notes`, with the same paths. To restore it in a checkout of this repository:

    git clone https://github.com/Gilzuk/relaynet2-defense-notes ../relaynet2-defense-notes
    cp -r ../relaynet2-defense-notes/defense .

`defense/` is git-ignored here; commit changes to it in the private repository. Earlier commits of this
public repository still contain the folder.
