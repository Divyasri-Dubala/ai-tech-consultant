"""Human feedback learning, 20-consecutive-unchanged autonomy rule, and safety revocation."""

from __future__ import annotations

from app.config import settings
from app.db import NEVER_AUTO_SEND_CATEGORIES, db_session, new_id, utc_now_iso
from app.schemas import (
    CategoryAutonomyStatus,
    EmailCategory,
    PromptVersionRecord,
    ReviewDecisionRequest,
    ReviewDecisionResponse,
)


def _normalize_text(text: str) -> str:
    """Normalized comparison rule: collapses trailing whitespace and CRLF differences."""
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").strip().splitlines())


def texts_match_unchanged(generated_draft: str, final_reply: str) -> bool:
    """Return True only when the human sent the exact draft without substantive changes."""
    return _normalize_text(generated_draft) == _normalize_text(final_reply)


def record_review_decision(
    email_id: str,
    decision: ReviewDecisionRequest,
    db_path: str | None = None,
) -> ReviewDecisionResponse:
    """Record human review, enforce idempotent simulated send, and update 20-streak autonomy counter."""
    now = utc_now_iso()
    with db_session(db_path) as conn:
        draft = conn.execute(
            "SELECT * FROM drafts WHERE email_id = ? ORDER BY created_at DESC LIMIT 1",
            (email_id,),
        ).fetchone()
        if not draft:
            raise ValueError(f"No draft found for email_id={email_id}")

        category = draft["category"]
        generated_reply = draft["suggested_reply"]
        final_reply = (
            decision.final_reply.strip()
            if decision.final_reply is not None and decision.final_reply.strip()
            else generated_reply
        )

        if decision.action == "approve":
            was_edited = not texts_match_unchanged(generated_reply, final_reply)
        elif decision.action == "edit_and_send":
            was_edited = not texts_match_unchanged(generated_reply, final_reply)
        else:
            was_edited = True

        # Idempotent send check (prevents duplicate sends on retries)
        sent = decision.action in {"approve", "edit_and_send"}
        idem_key = decision.idempotency_key or f"{email_id}:{draft['id']}"
        if sent:
            existing_send = conn.execute(
                "SELECT idempotency_key FROM send_log WHERE idempotency_key = ?",
                (idem_key,),
            ).fetchone()
            if not existing_send:
                conn.execute(
                    """
                    INSERT INTO send_log (idempotency_key, email_id, draft_id, final_reply, sent_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (idem_key, email_id, draft["id"], final_reply, now),
                )

        feedback_id = new_id("FB")
        conn.execute(
            """
            INSERT INTO feedback_records (
                id, email_id, draft_id, category, generated_draft, final_reply,
                action, was_edited, reviewer, correction_reason, prompt_version, model_used, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feedback_id,
                email_id,
                draft["id"],
                category,
                generated_reply,
                final_reply,
                decision.action,
                1 if was_edited else 0,
                decision.reviewer,
                decision.correction_reason,
                draft["prompt_version"],
                draft["model_used"],
                now,
            ),
        )

        # Update autonomy tracker
        aut = conn.execute(
            "SELECT * FROM category_autonomy WHERE category = ?", (category,)
        ).fetchone()
        streak = int(aut["consecutive_unchanged"])
        total_approved = int(aut["total_approved"])
        total_edited = int(aut["total_edited"])
        total_rejected = int(aut["total_rejected"])
        safety_restricted = bool(aut["safety_restricted"]) or (category in NEVER_AUTO_SEND_CATEGORIES)
        locked_reason = aut["locked_reason"]

        if decision.action == "approve" and not was_edited:
            streak += 1
            total_approved += 1
        elif decision.action in {"approve", "edit_and_send"} and was_edited:
            streak = 0
            total_edited += 1
            if bool(aut["autonomy_enabled"]):
                locked_reason = "Autonomy paused: reviewer edited draft, resetting consecutive streak."
        else:
            # reject or escalate
            streak = 0
            total_rejected += 1
            if bool(aut["autonomy_enabled"]):
                locked_reason = f"Autonomy revoked due to {decision.action} quality event."

        autonomy_eligible = (not safety_restricted) and (streak >= settings.autonomy_threshold)
        # Keep autonomy_enabled False until explicitly enabled or after quality event resets it
        autonomy_enabled = bool(aut["autonomy_enabled"]) and autonomy_eligible and not was_edited and decision.action == "approve"

        conn.execute(
            """
            UPDATE category_autonomy
            SET consecutive_unchanged = ?, autonomy_eligible = ?, autonomy_enabled = ?,
                locked_reason = ?, total_approved = ?, total_edited = ?, total_rejected = ?,
                updated_at = ?
            WHERE category = ?
            """,
            (
                streak,
                1 if autonomy_eligible else 0,
                1 if autonomy_enabled else 0,
                locked_reason,
                total_approved,
                total_edited,
                total_rejected,
                now,
                category,
            ),
        )

        new_status = "sent_simulated" if sent else decision.action
        conn.execute("UPDATE drafts SET status = ? WHERE id = ?", (new_status, draft["id"]))
        conn.execute("UPDATE emails SET status = ? WHERE id = ?", (new_status, email_id))

    return ReviewDecisionResponse(
        email_id=email_id,
        draft_id=draft["id"],
        action=decision.action,
        was_edited=was_edited,
        sent=sent,
        simulated_delivery=True,
        consecutive_unchanged=streak,
        autonomy_eligible=autonomy_eligible,
        autonomy_locked_reason=locked_reason,
        feedback_id=feedback_id,
    )


def get_autonomy_statuses(db_path: str | None = None) -> list[CategoryAutonomyStatus]:
    with db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM category_autonomy ORDER BY category").fetchall()
    return [
        CategoryAutonomyStatus(
            category=EmailCategory(r["category"]),
            consecutive_unchanged=r["consecutive_unchanged"],
            threshold=settings.autonomy_threshold,
            autonomy_eligible=bool(r["autonomy_eligible"]),
            autonomy_enabled=bool(r["autonomy_enabled"]),
            safety_restricted=bool(r["safety_restricted"]),
            locked_reason=r["locked_reason"],
            total_approved=r["total_approved"],
            total_edited=r["total_edited"],
            total_rejected=r["total_rejected"],
        )
        for r in rows
    ]


def toggle_category_autonomy(
    category: str, enable: bool, db_path: str | None = None
) -> CategoryAutonomyStatus:
    now = utc_now_iso()
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM category_autonomy WHERE category = ?", (category,)
        ).fetchone()
        if not row:
            raise ValueError(f"Unknown category: {category}")
        if enable and (row["safety_restricted"] or category in NEVER_AUTO_SEND_CATEGORIES):
            raise ValueError("Cannot enable autonomy for safety-restricted category.")
        if enable and not row["autonomy_eligible"]:
            raise ValueError(
                f"Category has {row['consecutive_unchanged']}/{settings.autonomy_threshold} unchanged approvals; not eligible yet."
            )
        conn.execute(
            """
            UPDATE category_autonomy
            SET autonomy_enabled = ?, locked_reason = ?, updated_at = ?
            WHERE category = ?
            """,
            (1 if enable else 0, None if enable else "Disabled manually by reviewer", now, category),
        )
        updated = conn.execute(
            "SELECT * FROM category_autonomy WHERE category = ?", (category,)
        ).fetchone()
    return CategoryAutonomyStatus(
        category=EmailCategory(updated["category"]),
        consecutive_unchanged=updated["consecutive_unchanged"],
        threshold=settings.autonomy_threshold,
        autonomy_eligible=bool(updated["autonomy_eligible"]),
        autonomy_enabled=bool(updated["autonomy_enabled"]),
        safety_restricted=bool(updated["safety_restricted"]),
        locked_reason=updated["locked_reason"],
        total_approved=updated["total_approved"],
        total_edited=updated["total_edited"],
        total_rejected=updated["total_rejected"],
    )


def create_prompt_version(
    version: str,
    system_instruction: str,
    notes: str = "",
    activate: bool = True,
    db_path: str | None = None,
) -> PromptVersionRecord:
    now = utc_now_iso()
    with db_session(db_path) as conn:
        if activate:
            conn.execute("UPDATE prompt_versions SET is_active = 0")
        conn.execute(
            """
            INSERT OR REPLACE INTO prompt_versions (version, system_instruction, notes, is_active, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (version, system_instruction, notes, 1 if activate else 0, now),
        )
    return PromptVersionRecord(
        version=version,
        system_instruction=system_instruction,
        notes=notes,
        is_active=activate,
        created_at=now,
    )
