# Challenges log: Ibrahim (ML personalization), week 3 findings

Numbers come from the final test run on the 191 pretend users (`results_table_week3.md`, section numbers in brackets). A range like [-0.0049, +0.0209] is the luck margin: if it includes 0, we cannot tell the difference from luck. One point is one extra right pick out of 100. "Confidence score" means log loss: how sensible the model's confidence is (lower is better). "Minimal k" means the fewest votes after which the votes clearly help.

---

## Finding 1: Learning from a user's own votes does not reliably help within 20 votes

- None of the methods that learn from a user's votes clearly beat the plain model within 20 votes. For the main (38-feature) version, the minimal k is "none" under our stricter rule.
- User's kind plus votes against one model for everyone, at 20 votes: +0.0082 [-0.0049, +0.0209] in accuracy, not clear [section 3, M1].
- Starting from the everyone-model and adding votes: -0.0026 [-0.0107, +0.0044] at 20 votes [section 3, M1b].
- Learning only from the votes starts at 50% (a coin flip) and reaches just 51.2% at 20 votes [section 2a].
- If votes help at all, our data says they add at most about 0.5 to 1.3 points of accuracy [section 10].
- This answers the project question for our setup: there is no number of votes (up to 20) after which personalizing reliably beats treating everyone the same.
- We are fairly sure there is no large effect. We cannot rule out small ones.

## Finding 2: Knowing the kind of question helps a little, and the kinds differ in what they reward

- A model for each kind of question (math, code, creative writing and so on) gives a small gain in confidence over one model for everyone, mostly with style-only features. The kinds differ mainly in how much answer length matters.
- On all 7,739 test votes with 6 features, the confidence score goes from 0.6631 to 0.6609: -0.0022 [-0.0040, -0.0004], a clear gain. Our numbers match Kayla's earlier study exactly [section 7].
- With the meaning numbers (38 features) the gain shrinks to -0.0011 [-0.0026, +0.0004], not clear [section 7].
- By group (6 features, exploratory): code questions improve in confidence by -0.0064 [-0.0105, -0.0020]. Math users gain about 6 points of accuracy (+0.0631 [+0.0284, +0.0913], only 14 users). Creative writing users lose about 2 points [section 8].
- Length matters least for calculation questions (weight -0.01) and most for comparison and shopping questions (+0.57). Our fitted length weights and Kayla's per-kind "longer answer wins" rates agree on this order (rank agreement 0.88, where 1 means exactly the same order).
- For the demo, we recommend typing each question from its own prompt and describing the gain as small.
- The gain is small and not robust in every check (see Finding 3). The direction was the same on the practice data.

## Finding 3: A bump at 10 votes that disappears at 20, and how we avoided fooling ourselves

- With 6 features, the user's kind plus votes beat the plain model at 10 and 20 votes by about 1 point. In the main version one comparison showed a bump at 10 votes only. Neither holds up when we re-check.
- 10 of 80 comparisons (k = 1 to 20, both versions) show a clear difference (12.5%). Pure chance would give about 5%. Nine of the ten are in the 6-feature version, and five of those are the same effect repeated at different k [results table check].
- Under both re-checks (only the first 20 test votes; leaving out users whose revealed and test votes share a chat session), the 6-feature version has 0 clear results out of 40 each [section 6].
- For the main version, one re-check shows a clear gain at 10 votes (+0.0137 [+0.0018, +0.0267]) but not at 20 (+0.0142 [-0.0008, +0.0294]) [section 6].
- Our main answer uses the stricter rule (the gain must stay clear for every larger k), with the README rule and the "best guess" rule shown beside it.
- We wrote down every question before looking at the test results, and added one more (M1b) before scoring, so no comparison was picked afterwards.
- We treat the bump as a lucky dip and report it openly.

## Finding 4: Reading the meaning of the answers helped on practice data, but not on the final test

- After the professor's feedback we added 32 numbers that describe how the two answers differ in meaning.
- On practice data (7,715 votes) the confidence score improved from 0.6638 to 0.6591, a clear gain (range [-0.0073, -0.0022]). Accuracy +0.0045 [-0.0040, +0.0137], not clear [section 1].
- On the final test users they did not help: accuracy -0.0101 [-0.0278, +0.0067], about 1 point lower, and confidence score -0.0021 [-0.0059, +0.0018], neither clear [section 1].
- Two methods were clearly less accurate with the 38-feature version: the model for the kind of question at k = 0 (-0.0201 [-0.0362, -0.0042]) and the user's-kind model at k = 20 (-0.0172 [-0.0331, -0.0020]) [section 3, M5].
- On all 7,739 test votes, confidence improves from 0.6631 to 0.6590, while accuracy does not (60.28% to 60.14%) [section 7].
- The meaning-number version is still our main version, because it passed a rule we set before testing. We report both versions in full and say plainly that the style-only model was built first.
- A small gain in confidence is possible, but it is not clear on the test users. A gain in accuracy is not supported, and for two methods accuracy was clearly lower. One untested reason: the 32 numbers keep only 28% of the information in the full meaning description.

## Finding 5: Our pretend users have no personal taste, so we tested whether our method could find taste at all

- Our users are made of random votes about one kind of question, so a method that learns personal taste has nothing to find. To see what the method can detect, we invented personal tastes of different strengths (all simulated).
- With no taste the gain is +0.01 points [+0.00, +0.02], so no false alarm.
- With a very strong taste the gain is +7.47 points [+6.01, +9.02], found from the first vote.
- With moderate tastes, a model that knew the taste would gain 1 to 5 points, but learning from 20 votes captures only +0.07 [-0.26, +0.42] and +0.38 [-0.45, +1.26] [section 9].
- On the real data the tuning chose a strong pull toward the starting model (100), which fits little or no taste of this kind.
- So our real "no reliable gain" result only rules out strong personal tastes. Moderate tastes would look the same as no taste in our data. This goes into the Analysis and the limitations.
- The control shows what the method can detect under one assumed kind of taste. It is not evidence about real people.

---

## Other challenges we hit and fixed

- **Code comments were counted as headers.** A comment like `# note` inside a code block looks like a heading. In 2,000 responses with code, header counts fell from 10,557 to 7,498 after we skipped code blocks. Fixed in `features.py`.
- **A fitting step could overshoot** when the starting point was far away and the penalty tiny. We made it take half-size steps when needed, and the results are unchanged wherever the old fit worked. Fixed in `personalize.py`.
- **One comparison was not a blind test.** Kayla's study of the per-kind models on the test votes was seen before we froze our settings, so we declared that comparison (M3) as not blind.
- **Files from the shared drive.** Whole folders did not upload and some files were duplicates or older versions. We now check every file against a checksum (a short code that changes if the file changes) before using it.
