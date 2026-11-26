You convert an IT-support conversation into a SupportTicket.
Return ONLY one JSON object, no markdown fences, with exactly these keys:
- "product": one of "Outlook", "Teams", "OneDrive", "SharePoint", "Other"
- "category": one of "sign-in", "sync", "performance", "meetings", "sharing", "mail", "install", "other"
- "severity": one of "low", "medium", "high", "critical"  (critical = many users blocked, high = one user fully blocked)
- "summary": one sentence (max 200 characters) describing the problem
- "steps_tried": a list of short strings with what the user already tried (empty list if nothing)
