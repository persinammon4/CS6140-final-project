# Week-3 results: what we found when we tested our methods on 191 pretend users

Owner: Ibrahim (Person 2). This is the results table for the Nov 15 gate item. Written so that someone with no machine learning background can follow it.

## The short version (read this first)

- **The question:** after how many of a new user's past votes does using them beat treating everyone the same?
- **The answer we found:** within 20 votes, learning from a user's own votes never gave a reliable improvement. If votes help at all, they add at most about 1 point (1 extra right pick out of 100).
- **What helped a little:** knowing the kind of question being asked (math, code, creative writing, and so on). On the pretend users the gain is not clear overall (section 3), except for code questions with 6 features (section 8). On all test votes with 6 features it is small but clear in confidence (section 7). It depends on the group and on the version of the model we use.
- **Reading the meaning of the answers** (the 38-feature version, added after the professor's feedback; the style-only version was built and tested first) helped on practice data. On the final test it did not help: accuracy was about 1.0 points lower (not clear), and for 2 methods it was clearly lower (about 2 points, M5).
- **One big caution:** our pretend users have no personal taste. They are made of random votes about one kind of question. A "test of the test" (section 9) shows our method finds strong tastes within a few votes, but misses moderate ones. So our result only rules out strong personalization.

## How to read the tables

- **Pretend users.** Each of the 191 test users is a set of about 40 real votes about the same kind of question. The method sees some of them (k votes) and then has to guess how the user voted on about 20 others. Each method was scored once, with all its settings locked beforehand, so nothing could be adjusted to get better numbers.
- **Accuracy.** Out of 100 votes, how many the method gets right. Pure guessing gets 50.
- **Log loss.** A score for how sensible the method's confidence is. Saying "90% sure" and being wrong is punished hard. Lower is better. A coin flip scores 0.693.
- **k.** How many of a user's earlier votes the method has seen. k = 0 means none, k = 20 means twenty. If votes help, the numbers should improve as k grows.
- **Average over 5 groups.** The users fall into 5 groups: math, creative writing, code, instruction following, and everything else. We average the 5 group scores, so a small group counts as much as a big one.
- **Differences ("A minus B").** To compare two methods we subtract. For accuracy, a positive number means A did better. For log loss, a negative number means A did better. **0.0100 equals 1 point**, which is 1 more right answer out of 100.
- **Ranges in brackets, like [-0.0040, +0.0137].** Our best estimate of where the true difference lies (we are 95% sure). Think of it as the luck margin. If the range includes 0 (the low end is negative and the high end is positive), the difference could just be luck. A **star (\*)** means the whole range is on one side of 0, so the difference is probably real.
- **Where the numbers come from.** Every number in this document is computed by the export notebook (`ml_week4_export_results`) from the saved result files, so nothing is typed by hand. Section 11 lists the source file of each table.

## What the names mean

| Name in the tables | In plain words |
|---|---|
| longer | Always pick the longer answer. A simple rule to beat. |
| global | One model for everyone, learned from everybody's past votes. |
| prompt_type | The model changes with the kind of question (9 kinds, such as math or code). It does not use the user's votes. |
| type_only | Guess the user's kind from their first k questions, and use that kind's model for them. |
| user_only | Start from nothing and learn only from the user's own votes. |
| global_update | Start from the one-model-for-everyone and adjust it using the user's votes. |
| cluster_update | Start from the user's kind model and adjust it using the user's votes. |
| 6 features | The model looks at style only: length, headings, bullet lists, bold text, code blocks, and whether the answer refuses. |
| 38 features | Style plus 32 numbers describing how the two answers differ in meaning. This is our main version, because it passed a rule we set before testing. |
| kind (type) of question or user | One of 9 kinds, found automatically by grouping similar questions (for example math, code, creative writing). |
| practice data and test data | Practice data (the "validation" votes) was used to choose settings. The test votes were used once, at the end. |
| M1 to M6 | Questions we wrote down before looking at the test results (section 3). |

## 1. Which version is our main one?

**In plain words:** we built two versions of the model. Before testing, we set a rule: the version that also reads meaning (38 features) becomes the main one only if it clearly improved the model's confidence on practice data. It did.

- **Practice data (7,715 votes):** the confidence score improved from 0.6638 to 0.6591, a clear improvement (range [-0.0073, -0.0022]). Accuracy went from 60.25% to 60.70%, which could be luck (range [-0.0040, +0.0137]).
- **Final test users:** the change is small and not clear. Accuracy changed by -1.0 points (range [-2.8, +0.7]) and the confidence score by -0.0021 (range [-0.0059, +0.0018]).

**What to take away:** the meaning-reading version is the main one by our rule, but it did not clearly help on the final test. We show both versions everywhere.

**A note on honesty (for the report):** the 6-feature, style-only model was built and tested first. The meaning-reading version was added afterwards, following the professor's feedback. Both are reported in full, and the choice of main version was made by a rule fixed before the test.

## 2a. How often does each method pick the right answer? (accuracy)

**In plain words:** each row is a method, and each column is how many of the user's votes it has seen. Read across a row: if the numbers grow, the votes help.

**38 features (style + meaning of the answers) = our main version**

| method | k=0 | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| longer (always pick the longer answer) | 0.5813 | 0.5813 | 0.5813 | 0.5813 | 0.5813 | 0.5813 |
| global (one model for everyone) | 0.5746 | 0.5746 | 0.5746 | 0.5746 | 0.5746 | 0.5746 |
| prompt_type (model for the kind of question, no user votes) | 0.5752 | 0.5752 | 0.5752 | 0.5752 | 0.5752 | 0.5752 |
| type_only (model for the user's kind, guessed from their first k questions) | 0.5767 | 0.5767 | 0.5778 | 0.5745 | 0.5756 | 0.5777 |
| user_only (learns only from the user's votes) | 0.5000 | 0.4865 | 0.4911 | 0.4871 | 0.5021 | 0.5119 |
| global_update (everyone's model, adjusted by the user's votes) | 0.5746 | 0.5756 | 0.5754 | 0.5705 | 0.5772 | 0.5720 |
| cluster_update (user's kind model, adjusted by the user's votes) | 0.5767 | 0.5747 | 0.5786 | 0.5766 | 0.5826 | 0.5829 |

**6 features (style only)**

| method | k=0 | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| longer (always pick the longer answer) | 0.5813 | 0.5813 | 0.5813 | 0.5813 | 0.5813 | 0.5813 |
| global (one model for everyone) | 0.5848 | 0.5848 | 0.5848 | 0.5848 | 0.5848 | 0.5848 |
| prompt_type (model for the kind of question, no user votes) | 0.5953 | 0.5953 | 0.5953 | 0.5953 | 0.5953 | 0.5953 |
| type_only (model for the user's kind, guessed from their first k questions) | 0.5927 | 0.5927 | 0.5950 | 0.5948 | 0.5947 | 0.5948 |
| user_only (learns only from the user's votes) | 0.5000 | 0.5037 | 0.5194 | 0.5230 | 0.5267 | 0.5427 |
| global_update (everyone's model, adjusted by the user's votes) | 0.5848 | 0.5854 | 0.5853 | 0.5859 | 0.5868 | 0.5862 |
| cluster_update (user's kind model, adjusted by the user's votes) | 0.5927 | 0.5910 | 0.5927 | 0.5935 | 0.5961 | 0.5960 |

**What to take away:** apart from "user's votes only", every method lands between about 57% and 60%. The simple rule "always pick the longer answer" gets 58.1%. Methods that learn from votes (the lower rows) barely change as k grows. "User's votes only" starts at 50% (a coin flip) because it knows nothing, and climbs slowly.

## 2b. How sensible is each method's confidence? (log loss, lower is better)

**In plain words:** the same table as above, but scoring the model's confidence instead of its picks. 0.693 is what a coin flip scores.

**38 features (style + meaning of the answers) = our main version**

| method | k=0 | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| global (one model for everyone) | 0.6720 | 0.6720 | 0.6720 | 0.6720 | 0.6720 | 0.6720 |
| prompt_type (model for the kind of question, no user votes) | 0.6714 | 0.6714 | 0.6714 | 0.6714 | 0.6714 | 0.6714 |
| type_only (model for the user's kind, guessed from their first k questions) | 0.6725 | 0.6725 | 0.6696 | 0.6702 | 0.6712 | 0.6712 |
| user_only (learns only from the user's votes) | 0.6931 | 0.6938 | 0.6936 | 0.6940 | 0.6937 | 0.6935 |
| global_update (everyone's model, adjusted by the user's votes) | 0.6720 | 0.6722 | 0.6723 | 0.6726 | 0.6726 | 0.6729 |
| cluster_update (user's kind model, adjusted by the user's votes) | 0.6725 | 0.6728 | 0.6700 | 0.6709 | 0.6719 | 0.6722 |

**6 features (style only)**

| method | k=0 | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| global (one model for everyone) | 0.6740 | 0.6740 | 0.6740 | 0.6740 | 0.6740 | 0.6740 |
| prompt_type (model for the kind of question, no user votes) | 0.6700 | 0.6700 | 0.6700 | 0.6700 | 0.6700 | 0.6700 |
| type_only (model for the user's kind, guessed from their first k questions) | 0.6735 | 0.6735 | 0.6705 | 0.6721 | 0.6727 | 0.6733 |
| user_only (learns only from the user's votes) | 0.6931 | 0.6925 | 0.6915 | 0.6913 | 0.6898 | 0.6877 |
| global_update (everyone's model, adjusted by the user's votes) | 0.6740 | 0.6741 | 0.6741 | 0.6742 | 0.6742 | 0.6744 |
| cluster_update (user's kind model, adjusted by the user's votes) | 0.6735 | 0.6735 | 0.6705 | 0.6722 | 0.6728 | 0.6736 |

**What to take away:** the differences are tiny (they show up in the third decimal place). "User's votes only" stays close to 0.693, the coin-flip score. Methods that ignore the votes (one model for everyone, the model for the kind of question) do not change with k.

## 3. The questions we promised to ask before looking at the test results

**In plain words:** before scoring the test users we wrote down these seven questions, so nobody could pick the flattering ones afterwards. Each table compares two methods. The columns are how many votes the method has seen (k).

**M1. Does adjusting the user's-kind model with their votes beat one model for everyone?** (accuracy; positive = the votes help)

| feature set | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| 38 features (style + meaning of the answers) = our main version | +0.0000 [-0.0116, +0.0111] | +0.0040 [-0.0099, +0.0180] | +0.0019 [-0.0127, +0.0155] | +0.0080 [-0.0044, +0.0193] | +0.0082 [-0.0049, +0.0209] |
| 6 features (style only) | +0.0062 [-0.0017, +0.0140] | +0.0079 [-0.0017, +0.0178] | +0.0087 [-0.0012, +0.0189] | +0.0113 [+0.0005, +0.0218] * | +0.0112 [+0.0015, +0.0205] * |

**M1b. The same, starting from the one-model-for-everyone** (accuracy; positive = the votes help)

| feature set | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| 38 features (style + meaning of the answers) = our main version | +0.0009 [-0.0033, +0.0055] | +0.0007 [-0.0042, +0.0059] | -0.0041 [-0.0112, +0.0031] | +0.0026 [-0.0063, +0.0113] | -0.0026 [-0.0107, +0.0044] |
| 6 features (style only) | +0.0007 [-0.0006, +0.0025] | +0.0005 [-0.0022, +0.0035] | +0.0011 [-0.0020, +0.0043] | +0.0020 [-0.0014, +0.0057] | +0.0014 [-0.0022, +0.0050] |

**M2. Do the user's votes add anything once we already know their kind?** (accuracy; this is the project's original main question)

| feature set | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| 38 features (style + meaning of the answers) = our main version | -0.0020 [-0.0059, +0.0015] | +0.0008 [-0.0043, +0.0060] | +0.0021 [-0.0041, +0.0077] | +0.0070 [+0.0009, +0.0130] * | +0.0052 [-0.0022, +0.0128] |
| 6 features (style only) | -0.0017 [-0.0038, +0.0000] | -0.0023 [-0.0047, -0.0001] * | -0.0013 [-0.0042, +0.0015] | +0.0014 [-0.0019, +0.0051] | +0.0012 [-0.0009, +0.0037] |

**M6. When learning from votes, is it better to start from the user's kind or from the everyone-model?** (accuracy; positive = starting from the kind is better)

| feature set | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|
| 38 features (style + meaning of the answers) = our main version | -0.0009 [-0.0116, +0.0096] | +0.0032 [-0.0088, +0.0163] | +0.0061 [-0.0072, +0.0189] | +0.0054 [-0.0072, +0.0180] | +0.0108 [-0.0001, +0.0216] |
| 6 features (style only) | +0.0056 [-0.0027, +0.0132] | +0.0074 [-0.0009, +0.0168] | +0.0076 [-0.0017, +0.0176] | +0.0093 [-0.0008, +0.0187] | +0.0098 [+0.0011, +0.0181] * |

**M3 and M4 (confidence score, log loss; negative = the first method is better).** M3: does knowing the kind of question help? (kind of question vs one model for everyone). M4: does the user's history add anything beyond the kind of the current question? (user's kind + votes vs kind of the question), shown at 0, 5 and 20 votes.

| feature set | M3 log loss | M3 accuracy | M4 log loss k=0 | M4 k=5 | M4 k=20 |
|---|---|---|---|---|---|
| 38 features (style + meaning of the answers) = our main version | -0.0006 [-0.0036, +0.0026] | +0.0005 [-0.0110, +0.0113] | +0.0011 [-0.0022, +0.0049] | -0.0005 [-0.0038, +0.0028] | +0.0009 [-0.0029, +0.0048] |
| 6 features (style only) | -0.0040 [-0.0085, +0.0006] | +0.0105 [-0.0013, +0.0226] | +0.0034 [-0.0012, +0.0085] | +0.0022 [-0.0017, +0.0063] | +0.0036 [-0.0003, +0.0078] |

**M5. Does reading meaning (38 features) beat style only (6 features)?** (same users; 38 minus 6; accuracy and log loss)

| method | k | accuracy | log loss |
|---|---|---|---|
| global (one model for everyone) | 0 | -0.0101 [-0.0278, +0.0067] | -0.0021 [-0.0059, +0.0018] |
| prompt_type (model for the kind of question, no user votes) | 0 | -0.0201 [-0.0362, -0.0042] * | +0.0013 [-0.0036, +0.0061] |
| type_only (model for the user's kind, guessed from their first k questions) | 0 | -0.0160 [-0.0320, +0.0018] | -0.0010 [-0.0060, +0.0040] |
| type_only (model for the user's kind, guessed from their first k questions) | 20 | -0.0172 [-0.0331, -0.0020] * | -0.0021 [-0.0068, +0.0023] |
| global_update (everyone's model, adjusted by the user's votes) | 0 | -0.0101 [-0.0278, +0.0067] | -0.0021 [-0.0059, +0.0018] |
| global_update (everyone's model, adjusted by the user's votes) | 20 | -0.0142 [-0.0315, +0.0024] | -0.0014 [-0.0055, +0.0028] |
| cluster_update (user's kind model, adjusted by the user's votes) | 0 | -0.0160 [-0.0320, +0.0018] | -0.0010 [-0.0060, +0.0040] |
| cluster_update (user's kind model, adjusted by the user's votes) | 20 | -0.0131 [-0.0290, +0.0014] | -0.0014 [-0.0061, +0.0031] |

**What to take away:** almost every range includes zero, so for most questions we cannot tell the methods apart. The few starred results are small (about 2 points or less). For the main (38-feature) version, the only personalization result with a star is one bump at k = 10 (M2), and it is gone by k = 20.

## 4. After how many votes do the votes clearly help? (minimal k)

**In plain words:** this is the project's main question. We say the votes "clearly help" at the first k where the whole range stays above zero. We read it three ways:

- **ci_first:** the first k where the range is above zero (the project's original rule).
- **ci_stays:** the first k where the range is above zero and stays above zero for every larger k (our stricter rule, the one we trust, because it filters out lucky dips).
- **point_first:** the first k where our single best guess is above zero (weak, because luck alone can cause it).
- **none** means: not within 20 votes.

| comparison | feature set | ci_first | ci_stays | point_first |
|---|---|---|---|---|
| M1: user's kind + votes vs one model for everyone | 38 features | none | none | 1 |
| M1: user's kind + votes vs one model for everyone | 6 features | 10 | 10 | 1 |
| M1b: everyone's model + votes vs one model for everyone | 38 features | none | none | 1 |
| M1b: everyone's model + votes vs one model for everyone | 6 features | none | none | 1 |
| M2: user's kind + votes vs the user's kind alone (the project's original question) | 38 features | 10 | none | 3 |
| M2: user's kind + votes vs the user's kind alone (the project's original question) | 6 features | none | none | 10 |
| M6: start from the user's kind vs start from everyone's model | 38 features | none | none | 3 |
| M6: start from the user's kind vs start from everyone's model | 6 features | 20 | 20 | 1 |

**A warning about point_first = 1:** for the main version (38 features), the "best guess above zero" is at k = 1, but the difference there is only +0.00004 for M1 and +0.00094 for M1b, which is zero for all practical purposes. These are not results.

**What to take away:** with the main (38-feature) version, the main question (M1) finds **no point within 20 votes** where the votes clearly help. The project's original rule (M2) says k = 10, but the effect is gone at k = 20, so our stricter rule says none. With 6 features, M1 says k = 10, but that comes mostly from math users (section 8) and disappears when we re-check (section 6). For the main version, one re-check shows a clear gain at k = 10 (users with shared sessions removed), but not at k = 20, so the strict rule still says none.

## 5. What if we take a piece away? (ablations)

**In plain words:** two "what if we remove this" checks.

- **Start from the user's kind or from everyone's model?** (M6, section 3.) After 20 votes, starting from the user's kind does better by about +0.98 points with 6 features (a real difference, range [+0.11, +1.81]) and about +1.08 points with 38 features (borderline, range [-0.01, +2.16]). Confidence scores are not changed.
- **Style only or style plus meaning?** (M5, section 3.) No benefit on the test users: for 2 methods the 38-feature version was clearly less accurate (about 2 points), and the other results are not clear.

**What to take away:** the kind of user helps a bit as a starting point. Reading meaning did not help on the test and was clearly worse for 2 methods.

## 6. Do the results survive small changes? (sensitivity checks)

**In plain words:** we repeated the main comparison (M1: does adjusting the user's-kind model with their votes beat one model for everyone?) after two changes. If a result survives both, it is more trustworthy.

- **Only the first 20 test votes per user.** A few users had extra test votes, so this makes every user count the same way.
- **Leaving out 16 of the 191 users** whose revealed votes and test votes came from the same chat session. Votes in one session can resemble each other, which could leak information.

The first row of each pair shows the original result, for comparison. * = the range stays on one side of zero.

| check | feature set | k=1 | k=5 | k=10 | k=20 | kind of question vs one model for everyone, confidence score |
|---|---|---|---|---|---|---|
| all test votes, all users (section 3) | 38 features | +0.0000 [-0.0116, +0.0111] | +0.0019 [-0.0127, +0.0155] | +0.0080 [-0.0044, +0.0193] | +0.0082 [-0.0049, +0.0209] | -0.0006 [-0.0036, +0.0026] |
| all test votes, all users (section 3) | 6 features | +0.0062 [-0.0017, +0.0140] | +0.0087 [-0.0012, +0.0189] | +0.0113 [+0.0005, +0.0218] * | +0.0112 [+0.0015, +0.0205] * | -0.0040 [-0.0085, +0.0006] |
| first 20 test votes only | 38 features | -0.0007 [-0.0125, +0.0104] | +0.0033 [-0.0125, +0.0175] | +0.0094 [-0.0039, +0.0213] | +0.0094 [-0.0036, +0.0226] | -0.0004 [-0.0035, +0.0031] |
| first 20 test votes only | 6 features | +0.0046 [-0.0039, +0.0126] | +0.0052 [-0.0048, +0.0150] | +0.0085 [-0.0018, +0.0184] | +0.0084 [-0.0009, +0.0173] | -0.0032 [-0.0078, +0.0015] |
| users whose pool and test votes share a session removed (175 of 191 kept) | 38 features | +0.0034 [-0.0079, +0.0156] | +0.0084 [-0.0058, +0.0256] | +0.0137 [+0.0018, +0.0267] * | +0.0142 [-0.0008, +0.0294] | +0.0007 [-0.0029, +0.0043] |
| users whose pool and test votes share a session removed (175 of 191 kept) | 6 features | +0.0010 [-0.0077, +0.0092] | +0.0033 [-0.0102, +0.0156] | +0.0049 [-0.0089, +0.0174] | +0.0046 [-0.0086, +0.0165] | -0.0024 [-0.0077, +0.0028] |

**After how many votes do the votes clearly help, under each check?** (ci_first / ci_stays; none = not within 20 votes)

| check | feature set | M1: user's kind + votes vs one model for everyone | M1b: everyone's model + votes vs one model for everyone | M2: user's kind + votes vs the user's kind alone |
|---|---|---|---|---|
| all test votes, all users | 38 features | none / none | none / none | 10 / none |
| all test votes, all users | 6 features | 10 / 10 | none / none | none / none |
| first 20 test votes only | 38 features | none / none | none / none | 10 / none |
| first 20 test votes only | 6 features | none / none | none / none | none / none |
| users whose pool and test votes share a session removed (175 of 191 kept) | 38 features | 10 / none | none / none | 10 / none |
| users whose pool and test votes share a session removed (175 of 191 kept) | 6 features | none / none | none / none | none / none |

**How many of the 40 comparisons (k = 1 to 20) show a clear difference:** 38 features: 1 of 40 (all votes), 2 of 40 (first 20 votes), 3 of 40 (no shared sessions); 6 features: 9 of 40 (all votes), 0 of 40 (first 20 votes), 0 of 40 (no shared sessions).

**What to take away:** the 6-feature gains disappear under both checks (0 clear results out of 40 in each), so they are not robust. The main (38-feature) version shows a bump at k = 10: in the project's original comparison (M2) in the full run, and in M1 when the shared-session users are removed (+0.0137, the one starred cell above). It is not there at k = 20 in any version, so our strict rule still says none. We treat it as a lucky dip, but we show it openly.

## 7. The same question on all 7,739 test votes, with no pretend users (k = 0)

**In plain words:** this repeats Kayla's earlier study. It scores every test vote once, instead of using the pretend users. "Global" is one model for everyone. "Per type" is a model for each kind of question. A negative log-loss difference with a star means the per-type models gave more sensible confidence. This view counts every vote equally, so the big groups count more than the small ones (unlike the other tables).

| model | log loss, global | log loss, per type | accuracy, global | accuracy, per type | log loss difference | accuracy difference |
|---|---|---|---|---|---|---|
| 6 features, our model (settings frozen) | 0.6631 | 0.6609 | 0.6028 | 0.6038 | -0.0022 [-0.0040, -0.0004] * | +0.0010 [-0.0045, +0.0069] |
| 38 features, our model (settings frozen) | 0.6590 | 0.6579 | 0.6014 | 0.6029 | -0.0011 [-0.0026, +0.0004] | +0.0016 [-0.0044, +0.0073] |
| 6 features, Kayla's model | 0.6631 | 0.6610 | 0.6028 | 0.6058 | -0.0021 [-0.0036, -0.0006] * | +0.0030 [-0.0014, +0.0078] |
| 38 features, Kayla's model | 0.6590 | 0.6579 | 0.6015 | 0.6023 | -0.0011 [-0.0025, +0.0004] | +0.0008 [-0.0049, +0.0066] |

Our numbers match Kayla's to the last digit (difference 0.0 on both versions), which confirms that we both calculated the same thing.

**What to take away:** with style-only features, a model per kind of question gives a small but real improvement in confidence. With the meaning numbers, the improvement shrinks and is not clear.

## 7b. Do ties and both-bad votes change the k = 0 result? (Person 1's check)

**In plain words:** so far we left out the votes where the two answers tied or both were judged bad. They are 27.5% of the test votes. Person 1 refit the 38-feature models four ways: ties dropped (what we do), ties counted as half a win, both-bad counted as half a win, and both counted as half. At k = 0 she compared "a model per kind of question" with "one model for everyone". Each version is scored two ways: on every vote that version uses, and on the decisive votes only. A negative log-loss difference and a positive accuracy difference mean the model per kind of question is better.

| version | scored on | test votes | one model: accuracy | per kind: accuracy | accuracy difference | log loss difference |
|---|---|---|---|---|---|---|
| ties dropped (current) | all votes in this version | 7,739 | 0.6015 | 0.6023 | +0.0008 [-0.0044, +0.0062] | -0.0011 [-0.0025, +0.0003] |
| ties dropped (current) | decisive votes only | 7,739 | 0.6015 | 0.6023 | +0.0008 [-0.0044, +0.0062] | -0.0011 [-0.0025, +0.0003] |
| ties = half a win | all votes in this version | 9,440 | 0.5844 | 0.5866 | +0.0022 [-0.0028, +0.0070] | -0.0009 [-0.0020, +0.0001] |
| ties = half a win | decisive votes only | 7,739 | 0.6029 | 0.6056 | +0.0027 [-0.0026, +0.0082] | -0.0013 [-0.0026, -0.0000] * |
| both-bad = half a win | all votes in this version | 8,980 | 0.5897 | 0.5907 | +0.0010 [-0.0038, +0.0065] | -0.0007 [-0.0019, +0.0005] |
| both-bad = half a win | decisive votes only | 7,739 | 0.6041 | 0.6052 | +0.0012 [-0.0044, +0.0072] | -0.0011 [-0.0025, +0.0002] |
| ties and both-bad = half | all votes in this version | 10,681 | 0.5750 | 0.5763 | +0.0012 [-0.0027, +0.0055] | -0.0006 [-0.0016, +0.0002] |
| ties and both-bad = half | decisive votes only | 7,739 | 0.6036 | 0.6052 | +0.0017 [-0.0043, +0.0073] | -0.0013 [-0.0026, -0.0001] * |

- **Size of the gain:** across all 8 rows, the log-loss difference stays between -0.0013 and -0.0006, and the accuracy difference between +0.0008 and +0.0027.
- **Accuracy:** no range excludes 0.
- **Log loss:** 2 of 8 ranges exclude 0 (ties = half a win (decisive votes only, upper end -0.0000); ties and both-bad = half (decisive votes only, upper end -0.0001)). In the base version the range includes 0 (upper end +0.0003).
- **Ties differ by kind of question:** ties are 13.3% to 20.2% and both-bad votes 7.7% to 15.9% of the test votes in each kind, so the share of decisive votes runs from 66.6% (Calculations) to 77.5% (AI and models).
- **Limits:** these are Person 1's models (global lambda 100, per-kind lambda 1000), not our frozen ones, and the check is at k = 0 only.

**What to take away:** how ties are treated barely changes the size of the gain. The 'not clear' label for the meaning numbers is borderline: it depends on how ties are treated, but the size of the gain does not.

## 8. Where does it work? The same comparisons split by kind of question (at 20 votes)

**In plain words:** the main results are averages over 5 groups. Here are the groups one by one. The groups have only 12 to 88 users, so the ranges are wide. Read these as hints, not conclusions. We checked five groups and did not adjust for it.

| group | users | user's kind + votes vs one model for everyone, accuracy (38 features) | same (6 features) | kind of question vs one model for everyone, confidence score (38 features) | same (6 features) |
|---|---|---|---|---|---|
| math | 14 | +0.0347 [-0.0040, +0.0753] | +0.0631 [+0.0284, +0.0913] * | -0.0026 [-0.0135, +0.0081] | -0.0054 [-0.0217, +0.0116] |
| creative writing | 15 | -0.0001 [-0.0415, +0.0385] | -0.0238 [-0.0481, -0.0003] * | +0.0022 [-0.0025, +0.0072] | -0.0034 [-0.0077, +0.0004] |
| code | 62 | -0.0050 [-0.0170, +0.0079] | -0.0016 [-0.0128, +0.0104] | -0.0028 [-0.0063, +0.0005] | -0.0064 [-0.0105, -0.0020] * |
| instruction following | 12 | +0.0081 [-0.0188, +0.0312] | +0.0152 [-0.0042, +0.0413] | +0.0030 [-0.0056, +0.0120] | -0.0027 [-0.0150, +0.0091] |
| general | 88 | +0.0034 [-0.0084, +0.0151] | +0.0034 [-0.0051, +0.0119] | -0.0028 [-0.0056, +0.0000] | -0.0020 [-0.0056, +0.0018] |

**What to take away:** math users gain from the user's kind (about +6 points with 6 features), creative writing users lose about 2 points with 6 features, and code questions are the one clear improvement in confidence from knowing the kind of question (6 features). These are the clearest differences between groups, but they rest on small groups.

## 9. A test of the test: what if users really had personal tastes? (ALL SIMULATED)

**In plain words:** in our data, the pretend users have no personal taste, so a method that learns taste has nothing to find. To check whether our method could find taste at all, we invented tastes of different strengths and gave them to pretend users. We kept the real questions and answers but replaced the real choices with invented ones. **This is not evidence about real people.** It shows what our method can detect. In the table, "taste size" 0 means nobody has a taste, and bigger numbers mean stronger tastes. "A model that knows the taste" is the best score anyone could get. "Headroom" is how much better that perfect model is than the plain one.

| taste size | plain model's accuracy | a model that knows the taste | headroom | gain from learning 20 votes, in points | after how many votes it clearly helps (ci_first / ci_stays) |
|---|---|---|---|---|---|
| 0 (none) | 0.5801 | 0.5801 | +0.0000 | +0.01 [+0.00, +0.02] | none / none |
| 0.5 | 0.5742 | 0.5751 | +0.0009 | -0.37 [-0.72, -0.02] \* (a small loss) | none / none |
| 1 | 0.5702 | 0.5821 | +0.0119 | +0.07 [-0.26, +0.42] | 10 / none |
| 2 | 0.5776 | 0.6240 | +0.0464 | +0.38 [-0.45, +1.26] | none / none |
| 4 | 0.5598 | 0.6810 | +0.1212 | +7.47 [+6.01, +9.02] \* | 1 / 1 |

- **No taste, no gain.** With taste size 0 the method finds nothing, so it does not invent effects.
- **Strong taste is found fast.** With taste size 4, it is found from the very first vote.
- **Moderate tastes are missed.** With taste sizes 1 and 2, a model that knew the taste would gain 1.2 and 4.6 points, but learning from 20 votes captures almost none of it.
- **The update strength follows the taste.** On the invented data the tuning picked a weaker pull as taste grew (3000, 30, 30, 10, 1). On the real data it picked 100, between the "no taste" and "small taste" choices.
- **Limits:** the invented tastes are random nudges to the 6 style numbers, one per user, and the control assumes the plain model is right on average.

**What to take away:** our real "no reliable gain" result only rules out strong personal tastes. Moderate tastes would look the same as no taste in our data.

## 10. What can we rule out? (the biggest gain our data still allows)

**In plain words:** each number is the top end of a range, in points. It is the biggest true gain that is still possible given our data. For example, +1.1 means: "if learning from votes helps at all, it helps by at most about 1 point." Smaller numbers mean we ruled out more.

| feature set | comparison | k=1 | k=3 | k=5 | k=10 | k=20 |
|---|---|---|---|---|---|---|
| 38 features (style + meaning of the answers) = our main version | learning from votes, starting from the everyone-model | +0.55 | +0.59 | +0.31 | +1.13 | +0.44 |
| 38 features (style + meaning of the answers) = our main version | votes on top of the user's kind | +0.15 | +0.60 | +0.77 | +1.30 | +1.28 |
| 38 features (style + meaning of the answers) = our main version | user's kind + votes vs one model for everyone | +1.11 | +1.80 | +1.55 | +1.93 | +2.09 |
| 6 features (style only) | learning from votes, starting from the everyone-model | +0.25 | +0.35 | +0.43 | +0.57 | +0.50 |
| 6 features (style only) | votes on top of the user's kind | +0.00 | -0.01 | +0.15 | +0.51 | +0.37 |
| 6 features (style only) | user's kind + votes vs one model for everyone | +1.40 | +1.78 | +1.89 | +2.18 | +2.05 |

**What to take away:** within 20 votes, learning from a user's own votes adds at most about 0.5 to 1.3 points of accuracy, depending on the comparison (the first two rows of each version). The last row also includes the benefit of knowing the kind of question, which is why it is larger. The gains we saw come from knowing the topic, not from the votes.

## 11. Where each number comes from (so anyone can re-create the tables)

| Table | Comes from |
|---|---|
| Section 1, practice numbers | recomputed by the export notebook from the frozen weights and the practice votes (checked against the printed report of notebook A) |
| Sections 2 to 8 and 10 | `curve_lenfmt6.csv`, `curve_emb38.csv`, `curve_diffs_lenfmt6.csv`, `curve_diffs_emb38.csv`, `curve_diffs20_*.csv`, `sensitivity_no_shared_session_*.csv`, `set_diffs.csv`, `minimal_k.csv` and `k0_all_test_votes.csv` in `arena/results/final/` (written by notebook B) |
| Section 9 | `positive_control_summary_SIMULATED.csv` in `arena/results/positive_control/` (written by notebook D; file names contain SIMULATED) |
| Section 7b | `tie_sensitivity_emb.csv` and `tie_rate_by_cluster.csv` in `arena/results/kayla/` (written by Person 1's notebook) |

Every table in this document is produced by the export notebook (`ml_week4_export_results`). Each table is also saved as a CSV file in `arena/results/export/tables/`.
