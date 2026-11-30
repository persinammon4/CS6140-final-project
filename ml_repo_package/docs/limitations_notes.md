# Limitations notes (ML part)

Written in plain language for the report. Numbers refer to `results_table_week3.md`.

## 1. Our users are made of topics, not people
- The 191 pretend users are sets of about 40 random votes about the same kind of question, written by many different people. They have no personal taste of their own.
- So our results show what happens when we adapt to a topic, not to a person. We cannot claim anything about personalizing to an individual.

## 2. Our test could only find strong personal tastes
- In a simulated check, our method finds a very strong taste from the first vote but misses moderate tastes even after 20 votes (section 9).
- "No reliable gain within 20 votes" therefore rules out only strong personalization. Moderate tastes would look the same as no taste.
- The check has its own caveat: the invented tastes are random nudges to the 6 style numbers, one per user, and it assumes the plain model is right on average. Real tastes could look different.

## 3. Short histories: we only tested up to 20 votes
- Each pretend user reveals at most 20 votes, and real sessions are short too. From Kayla's session counts, only 897 test votes remain after the first revealed vote, 289 after two, and 125 after three.
- Most sessions have one decisive vote: the 51,605 decisive votes sit in 45,778 sessions (1.13 per session). Only 3,985 sessions (8.7%) have two or more, only 7 have 11 or more, and none has 21 or more.
- So real sessions cannot test the 20-vote range at all, and we cannot say anything about what happens after 50 or 100 votes.

## 4. What the real-session check can and cannot support
- It uses real sessions with several votes and asks whether the first few votes help predict the later ones.
- It can give a first look at the effect of one revealed vote (897 votes). Kayla's earlier baseline at one revealed vote shows learning only from the votes (52.3% with 6 features, 53.3% with 38) doing worse than the plain model (56.5% and 58.3%).
- It cannot support anything at three or more votes (125 votes or fewer) or any claim about individuals, because a session is not guaranteed to be one person. The plan says to label the check exploratory when fewer than about 300 votes qualify, which applies from two votes onward.
- Monica's real-session numbers for the update methods are not in yet.

## 5. The base model is weak, so there is little to improve
- The plain model is right about 57 to 60 times out of 100, close to "always pick the longer answer" (58.1%). People disagree a lot about which answer is better.
- Even a perfect personalization step could add only a limited amount. Style numbers describe how an answer looks, not whether it is correct.
- The 32 meaning numbers keep only 28% of the information in the full meaning description (section 1 and Finding 4), so they add little.

## 6. Settings were chosen on practice data, so practice results look slightly better
- The number of kinds (9) and the strength settings were chosen on practice (validation) votes, so the practice results are slightly optimistic. The test users were scored once, with settings locked beforehand.
- We quote test numbers as findings. The meaning-number gain on practice data (-0.0047) did not carry over clearly to the test users (-0.0021).
- One comparison was not blind: Kayla's per-kind study on the test votes was seen before the freeze (M3 in section 3).

## 7. Many comparisons and small groups
- We looked at many comparisons, so some clear results are expected by chance (10 of 80 clear, about 5% expected, section 6).
- The groups are small (12 to 15 users for math, creative writing and instruction following), and we did not adjust for checking five groups. Per-group results are hints, not conclusions. We rely on pre-declared comparisons and the strict "stays clear" rule.
- 16 of 191 users had revealed and test votes from the same chat session. Removing them changes some results (section 6).

## 8. The data and the labels
- English only, clear winners only: we kept the 71,102 English votes (about half of the original data) and, of those, the 51,605 votes with a clear winner (72.6%). Ties (11,373) and "both bad" votes (8,124) are left out. They are 27.4% of the English votes and 27.5% of the test votes.
- Leaving out ties and both-bad votes does not change the size of the gain. Kayla checked this at k = 0 with 38 features (her models, not our frozen ones), refitting with ties, both-bad votes, or both counted as half a win.
  - In all 8 versions, the per-kind minus global difference stays between -0.0013 and -0.0006 in log loss and between +0.0008 and +0.0027 in accuracy.
  - No accuracy range excludes 0. Two log-loss ranges just exclude 0 (upper ends -0.0000 and -0.0001): the versions scored on decisive votes only, with ties as half and with ties and both-bad as half. In the base version the range includes 0 (upper end +0.0003).
  - So the "not clear" label for the meaning numbers is borderline, but the size of the gain does not depend on how ties are treated.
- Tie rates differ by kind of question. Ties are 13.3% to 20.2% of the test votes and both-bad votes 7.7% to 15.9%, so the share of decisive votes runs from 66.6% (calculations) to 77.5% (AI questions). Per-kind results are therefore based on different shares of the votes.
- The 9 kinds overlap heavily (the groups barely separate: a separation score called silhouette is about 0.01, where 0 means no separation), so the model is only weakly sure of a user's kind (confidence 0.03 to 0.12).
  - The choice of 9 kinds is weakly supported: on practice votes, 9 kinds gave a confidence score (log loss, lower is better) of 0.6609, against 0.6615 to 0.6623 for the other numbers tried (4 to 12).
  - The search tried 3 random starting points per fit, while the final clusters tried 10, so the search is rougher.
- The five groups come from automatic tags that overlap. A priority rule (math, then creative writing, then code, then instruction following, then general; the first match wins) gives each vote one label.
- Counting rules for the features are approximate (headers, bullets, bold, code, and a rule-of-thumb refusal flag). Meaning numbers use only the first 1,000 characters of each answer.

## 9. The demo
- The demo uses precomputed pairs and no live encoder, to stay simple and cheap in the cloud. It shows the type and the weights, but it cannot make claims our results do not support (see `interface_spec.md`, section 9).
