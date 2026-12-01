# Banking, ATM Installment, and Phishing SMS Scams in Taiwan

## 1. Common Financial Scam Scenarios in Taiwan
1. **ATM Installment Cancellation Scam (解除分期付款詐騙):**
   - **Tactic:** Scammers call pretending to be customer service from an e-commerce platform (e.g., Momo, Shopee, PChome), a bookstore, or a travel/airline booking site. They claim a clerk accidentally set the student's payment to "12 monthly installments" (誤設為分期付款) or "VIP auto-debit," and money will be deducted tonight unless canceled.
   - **Escalation:** Moments later, a fake "Bank Specialist" calls (using a spoofed local bank number) and instructs the student to go to an **ATM** or open **Mobile Banking**, switch the interface to English (to hide transfer labels), and enter a "verification code" (which is actually the scammer's bank account and transfer amount).
2. **Fake Chunghwa Post (中華郵政) / Bank Account Suspension SMS:**
   - **Tactic:** SMS or email claiming: *"Your Taiwan Post / CTBC / E.SUN account is temporarily locked due to abnormal login or unverified ARC data. Click here to update within 24 hours."*
   - **Mechanism:** The link leads to a cloned login page that steals online banking usernames, passwords, and SMS OTP codes.
3. **Fake Delivery Fee / Traffic Fine / eTag Phishing Links:**
   - **Tactic:** SMS claiming a small unpaid fee (e.g., NT$30–NT$150) for a missed parcel (7-Eleven / FamilyMart / Chunghwa Post) or highway toll, tricking the student into entering their Visa/Mastercard debit card details on a fake website.

## 2. Key Red Flags (Detection Signals for AI Classifier)
- **ATM Operation Instructions:** Any caller instructing you to visit an ATM or use mobile transfer functions to "cancel," "refund," or "verify" a transaction.
- **Suspicious URLs in SMS:** Links using non-official domains (e.g., `.top`, `.xyz`, `.vip`, shortened URLs, or misspelled bank/Chunghwa Post domains) asking for login credentials or credit card numbers.
- **After-Hours Urgency:** Calls received late at night or on weekends claiming an automatic deduction will happen at midnight (00:00).
- **Switching ATM Language to English:** Scammers explicitly ask non-native Chinese speakers (or even locals) to use the English menu at an ATM to disguise "Transfer (轉帳)" as "Cancel/Confirm."

## 3. Verification & Counter-Response Protocol
- **Official Verification:** Never call back the number shown on caller ID (due to `+` spoofing). Look at the physical bank card (e.g., Chunghwa Post, CTBC, First Bank) and dial the official 24-hour customer service number printed on the back, or call **165**.
- **Counter-Response (English):** "ATMs and mobile transfers cannot cancel installment payments or verify accounts. I will not click any SMS links or perform any ATM operations. I am hanging up to call the official number printed on the back of my bank card."
- **Counter-Response (Traditional Chinese / 繁體中文):** 「ATM 和網路轉帳完全沒有解除分期付款或身分驗證的功能。我不會點擊任何簡訊連結，也不會操作 ATM，我現在會掛斷電話並直接撥打金融卡背面的官方客服專線查證。」
