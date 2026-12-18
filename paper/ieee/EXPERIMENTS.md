# IEEE article revision history

## 2026-12-18 · R1 · CA02 Robot Route + 3GPP Indoor Factory

[Full article](RelayNet_IEEE_2026-12-18_CA02_Robot_Route_3GPP_Indoor_Factory_R1.pdf) · [Current article](main.pdf) · [Replication](REPRODUCE.md)

The footer identifies this edition on every page. Section VIII-F starts on page 11. Table 9 gives the reduced factory simulation with fresh paired trials. Table 10 gives the CA02 snapshot replay. Figure 7 on page 12 maps the robot route and relative channel power. The first hop uses measurements at 200 points on a single trip. The second hop is simulated.

SHA-256 of both release PDFs is `08f3e659a70e04f018f58413b4b8ea48fcf088bb117fcb502e2fe20d29bfc9ac`.

## Previous integrated experiments

[Preceding industrial telemetry edition](https://github.com/Gilzuk/relaynet2/blob/a5367b26cd5c20150398915d1ef10bbb8eb33064/paper/ieee/main.pdf) includes the fixed gateway, pilot recovery, quantization, parity controls and CPU timing. Earlier sections cover saturation, paired training, cascade detection, mobility, adaptive equalization, coding and service targets. The six static industrial responses are separate from the CA02 robot trip.

## Future article updates

Keep revisions on the IEEE article branch, outside the thesis. Update main.tex and main.pdf together. For each added experiment, include the experiment identifier, date and revision in the PDF footer and save a matching full copy named RelayNet_IEEE_YYYY-MM-DD_Experiment_Rn.pdf. Preserve prior snapshots. Prepend a history entry with the new results, page references and SHA-256. Check the two PDFs byte for byte and verify the remote files after publishing.
