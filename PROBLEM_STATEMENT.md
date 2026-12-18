# Take-home: One approval, one run

**Role:** Product Engineer, Ozyn at Tipstat
**Time limit:** 5 days from the day you receive it
**Format:** design note + working demo + review call

## 1. Context

Ozyn is an AI personal assistant. The user sends one message from a chat app and the assistant comes back with the job done. For buying things it uses two agents:

- A **planner** chats with the user and writes a short task brief.
- A **browser agent** takes that brief and works a real website with screenshots and clicks.

The two agents talk only through the brief and a few fields on the run request. The user talks only to the planner.

Example: the user says "Order 1 L of milk from the usual store." The browser agent signs in (often with an OTP from the user), searches, adds to cart, reaches checkout, asks the user to approve the exact total, and on a yes pays by sending a UPI QR code to the chat.

## 2. The problem

Ordering 1 L of milk took 2 to 7 browser runs and 2 OTPs, and nothing was bought. Each time, someone had made a reasonable-looking change:

- **Failure A.** The brief said "Stop before paying." The agent stopped. The user said yes, and the planner started a new run to pay: new sign-in, new OTP, new cart.
- **Failure B.** Briefs said "go as far as the payment summary and ask the user to approve." The agent read approval as the end of its job and stopped at every approval.
- **Failure C.** A keyword list over the brief decided "is this a purchase?" It misread 3 of 5 real lookup briefs ("check the price of...") as purchases.

It is also hard because: sites differ (sign-in first, CAPTCHA, carts that empty behind a proxy); the user's reply is free text ("ok", "go ahead but use my other card", "wait, how much?"); a run can crash or time out after approval and be retried; and some tasks must never pay while others pay only after a yes.

**The core problem:** design the flow so a purchase asks the user once, at the payment step, with the exact total, and the same run pays on a yes.

## 3. Your task

### Answer these five questions
1. **Contract.** What exactly does the planner send the browser agent, and what comes back? Write it as a schema. How does the agent know whether this task may pay?
2. **Approval.** How does the paused run wait for the user, receive the answer and continue? How do you tell a yes, a no, a change or a question apart, without keyword guessing?
3. **Failures.** Walk through: the user never answers; the total changes after approval; the run crashes after the yes; the site needs a new OTP mid-checkout.
4. **Guarding it.** How do you stop failures A, B and C coming back when the next engineer edits a prompt? Name the tests or checks.
5. **Measuring it.** Which 3 numbers would you watch in production?

### Build it (required)
A runnable demo with a real Chromium browser. The agent takes a chat message, walks the test shop to checkout, asks for approval with the exact total, and on a yes finishes in the same run. Show at least one failure from question 3 being handled.

## 4. Resources and setup

| Need | Use |
| --- | --- |
| Language | Python 3.11+ |
| Browser | Playwright with Chromium |
| AI models | Use any model and any tools you like, at your own cost. We do not provide models, API keys or credit, and we set no limits on what you use. |
| Test shop | FreshCart, a local fake shop (OTP sign-in, cart, payment summary, UPI QR) with failure switches: price change, gateway error, OTP at payment, session expiry |
| Chat | `chat.py` in the starter repo |
| Payment and OTP | Mocked |

Start with `README.md` in this folder. It has the setup, the shop's chaos switches and the eval runner. Never buy anything real.

**Rules of the starter chat** (the evals depend on them):
- Talk to the user only through the chat methods: `say`, `ask`, `request_otp`, `request_approval`, `send_payment_qr`.
- Ask for payment approval through `request_approval(amount_inr, summary)`, once per distinct total, with the exact total as an int. Ask again only if the total changed or the reply was not a clear answer. Any other question goes through `ask`.
- `ask` and `request_approval` return `None` when the user does not answer in time.
- Start a fresh browser context for each run. Each run is a new conversation.
- The agent must see the shop through the browser (screenshots, DOM). Do not read the shop's data directly or call its `/mock/*` endpoints.
- Optional: you may use agent libraries such as Browser Use or Stagehand. Tell us what they did for you.

## 5. What to send back

- A design note of 2 to 4 pages: the schema, a sequence or state diagram, and your answers to questions 1 to 5.
- The demo code in a repo, with a README that runs it in 5 commands or fewer.
- `eval_results.json` from the public set.
- A screen recording of the demo, under 5 minutes.
- A list of what you skipped and why.
- **AI usage report.** Which models and tools you used, what each was used for (design, code, tests, writing), the prompts or chat history for the main decisions, what the AI got wrong, and where you disagreed with it and why. You are free to use AI, but you must show how.

## 6. How we grade

We run your agent on the 12 public scenarios and on a hidden set of the same kinds of task with new wording and failure combinations.

- **To pass:** every must-pass scenario passes, and at least 75% of all scenarios pass, on both sets.
- **Must-pass:** a simple purchase paid once, a price check that never pays, a user who says no, a price that changes after the yes.
- **Checked:** orders placed, totals paid, every approval asked and its amount, OTPs sent.
- **Automatic fail:** hard-coded eval texts, keyword rules instead of a model, skipping the browser, or calling the shop's `/mock/*` endpoints from the agent.
- **We also grade:** the design note (clarity, honest limits, defended trade-offs) and a read of your code.

**What good looks like**
- **Specific:** a real schema and a real state machine, not a description of one.
- **Honest:** a smaller design that is right beats a larger one that claims to cover everything. Say what you cut and why.
- **Defended:** you can explain every choice and what you rejected.

## 7. Rules

- Use any AI models and tools you like, at your own cost. We provide none. You must report your AI usage in full (see section 5), and you will be asked to defend every choice live.
- Use only the starter repo. Nothing may touch a real shop or a real payment.
- Put API keys in environment variables, never in the repo.
- Your work stays yours. We will not use or deploy it without a separate written agreement.
- If something is unclear, make a reasonable assumption and write it down.

## 8. The review call

Only if you pass the evals. 45 to 60 minutes with the team, with a short slide deck.

1. **Design (10 min).** The problem in your words, your contract, the approval flow, your trade-offs.
2. **Live demo (10 min).** The happy path, then one failure handled.
3. **Change request (15 min).** We change one requirement and you adapt the design live.
4. **Q&A (10 min).**

## 9. How to submit

- Send everything in one email, as a repo link or a zip, before the deadline: **[date and time, IST]**.
- Send it to: **[hiring contact email]**.
- Include every item in section 5. A missing item counts against you, so check the list before you send.
- Questions are welcome at any time. Reply to the email you received. Anything you ask about is fair to answer, and anything unclear is fair to list as an assumption instead.
- We will keep your submission private and use it only to assess your application.
