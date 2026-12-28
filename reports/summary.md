# Can a computer spot faulty products after seeing only good ones?

**Yes, as a helper, not yet as a judge.** In the final test it caught 153 of 161 defective parts, about 95 in 100. It also stopped 5 of 35 good parts by mistake, about 1 in 7. So it can choose which parts a person should check, but it should not reject parts alone.

## The idea

Defects are rare and always different, so it is hard to collect examples of them. Photos of good parts are easy to get. The system studies those, then marks whatever does not look like them.

![The system learns from good parts, looks at a new one and marks what is unusual](figures/idea.png)

## What happened in the test

We tried it on 196 photos it had never seen: bottles, pills and capsules.

![Each part of the final test as a dot, with the mistakes in dark](figures/every_part.png)

- **It is much better than a simpler method,** which caught 73 of the same 161 defective parts. The simpler method stopped fewer good parts by mistake: 2 instead of 5.
- **What it misses:** mostly small chips on the edge of pills and faint scratches.
- **It shows where to look:** in 144 of the 153 parts it caught, it pointed at the real defect.

## What it means for a production line

| If you want to... | Is it ready? |
|---|---|
| Send suspicious parts to a person, with the area to check | Worth a trial |
| Reject parts automatically | No: too many good parts would be lost |

## What we do not know yet

- **How it works on a real line.** These photos were taken in ideal conditions: same camera, good light, every part in the same position.
- **The exact number of false alarms.** With only 35 good parts in the test, the true figure could be between 6 and 29 in 100.

**The next step** would be to collect a few hundred photos of good parts from a real line, use them to set the alarm level better, and test again on new parts.

---

Full details: [final report](final_report.md). Images from MVTec AD, Bergmann et al., CC BY-NC-SA 4.0, https://www.mvtec.com/company/research/datasets/mvtec-ad. The figures that contain them are shared under the same licence.
