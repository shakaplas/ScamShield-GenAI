# ScamShield-GenAI: Real-Time Social Engineering & Fraud Defense

**ScamShield-GenAI** is a bilingual (English & Traditional Chinese `zh-TW`) real-time Counter-Response Copilot designed to protect international students in Taiwan from social engineering, telecom fraud, and phishing scams.

---

## Repository Structure

```text
ScamShield-GenAI/
├── README.md
├── src/
│   └── requirements.txt
└── data/
    ├── raw/
    │   └── sms_spam_base.jsonl          # Base raw SMS/message corpus
    ├── synthetic/
    │   └── train_dataset.jsonl          # Bilingual multi-turn training dataset
    ├── rag_docs/                        # Official Taiwan anti-fraud knowledge base
    │   ├── 01_taiwan_165_official_protocols.md
    │   ├── 02_immigration_arc_authority_scams.md
    │   ├── 03_banking_atm_installment_scams.md
    │   └── 04_campus_housing_parttime_line_scams.md
    └── test_heldout/
        └── test_dataset.jsonl           # Unseen held-out evaluation set (DO NOT train on this)
