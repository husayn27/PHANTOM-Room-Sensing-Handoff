# Two-link sensing update

The door-side path is 1 → 2 and the bed-side path is 1 → 3. The live map follows the board arrangement in the supplied photo. Reload the live page to pick up the map and receiver labels.

The Mac collected both receivers in one file during the December 2 run starting at 13:16:27. Its manifest explicitly marks the data as unlabeled. Dashboard prompts from the original running process were ignored. Use these data for acquisition, timing, visualization, dropout and replay tests. Occupant count, movement and position have no ground truth in this recording.

Open Replay-Latest-Capture.command for a self-contained viewer generated from the newest capture. It runs inference on the saved frames, shows both streams on a shared time axis, and plots deviations of each subcarrier from its median over the recording. Half-second median amplitudes summarize each plotted column. A missing receiver is rendered in gray. For real-time paced replay use the existing Python environment and run phantom_usb_zones.py --replay followed by the frames.jsonl path. Set PHANTOM_USB_PORT to a free port if the live collector is already running.

On the next normal live launch, the collector samples and writes receiver health every five seconds with a bounded one-hour history, even if the dashboard is closed. The diagnostics panel offers a JSON download once the report exists and the page is reloaded. The unprompted recording button captures four minutes from both receivers with an explicit unlabeled manifest.

The paired BUET benchmark uses the published recording splits, shared feature extraction and a forest trained on both receivers in training recordings only. Predictions are averaged over each recording separately before combining receivers because the two exported elapsed-time clocks have independent origins. On ten test recordings, receiver 1 correctly classified nine, receiver 2 nine, and the mean score ten. This is a whole-recording benchmark on six quiet and four motion trials. It supplies no event latency or position accuracy.

In the local four-second-window regression set the forest correctly classified 45/48 windows. Requiring 90% model agreement admitted only 21/48 windows and missed or abstained on twelve motion windows. The live detector retains its existing operating point.

The reproducible dropout test removes seconds 12 through 24 of one receiver in the new recording, checking the healthy receiver against an unmodified replay. Fresh decisions resumed after 4.09 s for receiver 2 and 4.04 s for receiver 3. This measures software recovery after a packet gap. Physical cable reconnection and one-hour stability remain unverified.

## Parallel fast inference and crossing evidence

The 0.75-second candidate now trains on classroom trials and both public BUET receivers. Run phantom_pooled_fast.py with the BUET archive to reproduce it. BUET validation selected a forest over gradient boosting. On the same archived room clips as the previous short-window model, it correctly classified 74/99 movement windows and 165/165 quiet windows. The previous short-window model classified 60/99 and 165/165 respectively. These trials have been reused during development. No event-onset annotations were available.

The four-second detector drives occupancy and crossing decisions. The shorter detector runs independently in the updated collector and in two-link replay. The synchronized replay comparison in phantom_detector_comparison.py samples both outputs once per second after warm-up. On the mixed seated/walking clip only the fast detector fired at one sampled instant, only the primary fired at seven, both fired at three, and neither fired at ten. The decoder input, bounded window, gap rejection and motion output are shared between live and replay.

The browser now totals crossing outcomes by expected path and exports its local trial history. On an updated server, existing and new trial records sync to recordings/crossings.sqlite with idempotent writes keyed by start and location. The running instance can serve the new page immediately. Server-side persistence and parallel live inference activate with a normal relaunch.

The one-hour receiver check started at approximately 13:26 ET. It samples successful and failed dashboard requests, preserves snapshots in browser storage, and shows the longest sampling interval to reveal sleep or throttling. This run has no occupancy labels. Review sampling coverage before interpreting reliability.
