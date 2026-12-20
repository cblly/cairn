# Running Cairn inside other people's apps

Research and proposal, December 2026. Nothing here is built yet. It is not legal advice.

**The idea:** pay app owners to let their users' devices do a little training in the background, much as Opensignal collects network measurements through partner apps.

**The short answer:** it can work on Windows, macOS and Linux desktop apps, and possibly on Android, if each user is asked first and can switch it off. On iPhone it very likely breaks Apple's rules. Doing it without asking users is not an option anywhere: that is what companies have been prosecuted for.

## How Opensignal does it

Opensignal collects measurements through its own apps and selected partner apps, in use and in the background. Its [data privacy charter](https://opensignal.com/apps/data-privacy-charter) says it requires "affirmative and explicit user consent for all data", and that users can switch it on or off in the app's settings. Its [privacy policy](https://opensignal.com/terms) has partner apps show Opensignal's own disclosure and consent step. I found no public figures for what it pays partners.

The important difference: a measurement takes moments. Training uses the processor for minutes, so it costs the user electricity, heat, battery life and noise. People need to be told more, and app stores look harder.

## What each platform allows

| Platform | Rule | Verdict |
| --- | --- | --- |
| **Desktop, own installer** | No store rules. Consumer, privacy and computer misuse law apply | **Start here** |
| **Microsoft Store** | [10.2.6](https://learn.microsoft.com/en-us/windows/apps/publish/store-policies) bans on-device crypto mining. 10.2.3 bans bundled software the developer did not make that does not improve the product. Training for pay is not mentioned | Unclear; ask Microsoft first |
| **Google Play** | [Blockchain policy](https://support.google.com/googleplay/android-developer/answer/13607354?hl=en) bans on-device mining. [Device and Network Abuse](https://support.google.com/googleplay/android-developer/answer/16559646?hl=en) covers SDKs, downloaded code and bypassing power management. [App owners answer for their SDKs](https://support.google.com/googleplay/android-developer/answer/13326895?hl=en). Training for pay is not mentioned | Possible with consent; get a written answer first |
| **iPhone and iPad** | [Guideline 2.4.2](https://developer.apple.com/app-store/review/guidelines/): apps "may not run unrelated background processes, such as cryptocurrency mining" | **Avoid.** Training for someone else is hard to call related |
| **Steam** | [Onboarding rules](https://partner.steamgames.com/doc/gettingstarted/onboarding) bar changing customers' computers "in unexpected or harmful ways", and apps built on blockchain that issue or exchange cryptocurrency | Only with no token in the game; ask Valve first |
| **Smart TVs** | Amazon bans apps that run proxy services for others, and Roku reportedly does too ([Help Net Security](https://www.helpnetsecurity.com/2026/06/23/tv-residential-proxy-sdk/)) | Avoid |

Only the quoted or linked rules are the platforms' own. The verdicts are my reading. No store I checked expressly allows or bans paid, opt-in training for others.

## The law

- **UK:** under PECR regulation 6, storing or accessing information on someone's device needs prior consent unless an exception applies. The [ICO](https://ico.org.uk/for-organisations/direct-marketing-and-privacy-and-electronic-communications/guidance-on-the-use-of-storage-and-access-technologies/what-are-the-pecr-rules/) says this covers SDKs in apps. [Valid consent](https://ico.org.uk/for-organisations/direct-marketing-and-privacy-and-electronic-communications/guidance-on-the-use-of-storage-and-access-technologies/how-do-we-manage-consent-in-practice/) is a clear action, separate from the terms and conditions, names the third party, and is as easy to refuse and withdraw as to give. The EU has a similar rule.
- **Using a computer without permission** can be a crime, for example under the UK's Computer Misuse Act. Running someone else's program on a person's machine without telling them risks exactly that.
- **Children:** consent from under-18s is a problem of its own. Leave out apps aimed at them.

## What went wrong before

- **ESEA, 2013.** A gaming client secretly mined bitcoin on about 14,000 computers while users were away. It made about $3,500 and led to a [$1 million settlement](https://nj.gov/oag/newsreleases13/pr20131119a.html) with New Jersey, $325,000 of it payable and the rest suspended. Waiting until the user was away was part of the complaint, not a defence.
- **Bright SDK on smart TVs, 2026.** Apps did ask, but once, and the program [kept running after the app was closed](https://www.helpnetsecurity.com/2026/06/23/tv-residential-proxy-sdk/). Asking once and then staying out of sight was enough to cause a scandal.
- **Massive.** The closest match to this idea. It raised $11 million in 2021 for an SDK that lets users [pay for apps with spare computing power](https://techcrunch.com/2021/11/30/massive-wants-to-rent-your-spare-compute-power-to-pay-for-apps), strictly opt-in, with about 50,000 computers at the time. Today it [sells internet access through users' connections](https://www.joinmassive.com/residential-proxies). I found no explanation, but it suggests spare processor time alone was hard to sell.

## Does the money work?

This is the weakest point, so test it before building much.

- On Salad, where people rent out gaming PCs, a third-party guide puts an RTX 3060 at [about $1 to $3 a day](https://raw.githubusercontent.com/GeiserX/CashPilot/HEAD/docs/guides/salad.md), running most of the day.
- My own rough estimate for an ordinary laptop: 4 cores for 2 idle hours a day is 240 core-hours a month. At about one US cent per core-hour, a typical price for spare cloud capacity, that is **at most about $2.40 a month** before checking costs, Cairn's share and the app owner's share. A phone would earn a fraction of that.
- If 5% of users agree, an app with 100,000 users would have 5,000 devices and at most about $12,000 a month to share, if sponsors buy all of it. Both the 5% and full demand are guesses.

So: gaming PCs with good graphics cards are worth asking. Phones probably are not.

## Proposed design

Most of the parts exist now that Cairn accepts donated compute.

1. **The app shows Cairn's consent screen**, after its own welcome screens, never inside the terms. It says who, what, when, how much, and what the user gets. "Not now" is as big as "Allow".
2. **The user gets something**: no ads, a premium feature, or a share of the money. This makes it a fair trade instead of a hidden cost.
3. **Work runs politely**, using the rules `cairn donate` already has: mains power, computer idle, low priority, a share of the time, a daily limit. It stops when the app is closed.
4. **It is always visible**: an icon while working, a monthly summary, and one switch to turn it off. Ask again every few months.
5. **The app owner stakes once, for all its devices** (a "fleet"). Pay goes to the owner's account. Users never see a wallet or a token, which also keeps the app clear of the stores' crypto rules.
6. **Devices are checked like donors**: every result at first, then fewer. If a fleet sends fakes, its owner's stake is at risk, so owners have a reason not to fake users.
7. **Proof of consent**: each device signs a record of what it agreed to and when. No record, no work and no pay. Spot checks on partner apps.
8. **Only public or fully anonymous training data** goes to these devices, because anyone can look inside their own computer. Nothing is read from the device: no files, contacts or location.

"Randomly borrowing" compute fits this only in one sense: Cairn chooses when, within limits the user agreed to. It cannot mean unannounced.

### What has to be built

- **A small native runner.** Today's node needs Python and PyTorch, hundreds of megabytes. An SDK needs a few, for Windows first. Its results must also pass the same audits, which has to be proven per platform.
- **Fleets**: staking on behalf of many devices, pay by fleet, limits per fleet.
- **Consent screen and records**, and a page where partners see devices and earnings.

## Suggested path

1. **Ask before building.** Talk to 5 to 10 desktop app or game developers. Would they show the consent screen, and for how much? Ask one sponsor what they would pay for this compute.
2. **Try it without an SDK.** A partner offers its users a premium feature for running `cairn donate`. That shows how many people say yes, at almost no cost.
3. **If at least a few percent agree and a sponsor pays,** build the Windows runner, fleets and the consent screen, with one partner.
4. **Android after that,** and only with a written answer from Google. Its [WorkManager](https://developer.android.com/develop/background-work/background-tasks/persistent/getting-started/define-work) can limit work to charging, idle and unmetered Wi-Fi.
5. **Get legal advice** on consent, consumer law and tax on payments before step 3.
