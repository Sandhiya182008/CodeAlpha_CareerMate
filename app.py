"""Streamlit frontend for CareerMate — AI-Powered Career & Placement FAQ Chatbot."""

from collections import defaultdict
from typing import Any, Dict, List, Optional

import streamlit as st

from src.matcher import FAQMatcher

FAQ_CATEGORIES = (
    "Placement Preparation",
    "Internships",
    "Resume Building",
    "Interview Preparation",
    "Technical & Career Skills",
)

WELCOME_MESSAGE = (
    "Hi! I'm **CareerMate**, your smart career and placement assistant. "
    "Ask me a question below or pick a topic from the sidebar to explore curated "
    "guidance for college students and freshers."
)


@st.cache_resource(max_entries=1)
def get_matcher() -> FAQMatcher:
    """Create and cache a single FAQMatcher instance across Streamlit reruns."""
    return FAQMatcher()


def build_category_questions(faqs: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Group canonical FAQ questions from the loaded dataset by category."""
    grouped: Dict[str, List[str]] = defaultdict(list)
    for faq in faqs:
        category = faq.get("category")
        question = faq.get("question")
        if isinstance(category, str) and isinstance(question, str):
            grouped[category].append(question)
    return dict(grouped)


def get_starter_questions(faqs_by_category: Dict[str, List[str]]) -> List[str]:
    """Select one representative FAQ question per supported category."""
    starters: List[str] = []
    for category in FAQ_CATEGORIES:
        questions = faqs_by_category.get(category, [])
        if questions:
            starters.append(questions[0])
    return starters


def initialize_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def clear_chat_history() -> None:
    """Reset the conversation history and clear any selected starter pill."""
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.pop("starter_pills", None)


def render_sidebar(faqs_by_category: Dict[str, List[str]]) -> None:
    """Render branding, chat reset control, FAQ category browser, and project info."""
    with st.sidebar:
        st.header("CareerMate", icon=":material/school:")
        st.caption("Your Smart Career & Placement Assistant")

        if st.button(
            "New chat",
            icon=":material/add_comment:",
            type="primary",
            width="stretch",
            key="clear_chat_button",
        ):
            clear_chat_history()
            st.rerun()

        st.space("small")
        st.subheader("FAQ categories", icon=":material/folder:")
        selected_category = st.selectbox(
            "Select a category",
            FAQ_CATEGORIES,
            key="selected_category",
        )

        suggestions = faqs_by_category.get(selected_category, [])[:4]
        if suggestions:
            st.caption("Click a question to ask:")
            for idx, question in enumerate(suggestions):
                if st.button(
                    question,
                    key=f"sidebar_faq_{selected_category}_{idx}",
                    width="stretch",
                ):
                    st.session_state.pending_prompt = question

        st.space("small")
        st.subheader("About CareerMate", icon=":material/info:")
        st.caption(
            "Built for the CodeAlpha AI Internship. CareerMate uses NLTK text "
            "preprocessing, TF-IDF vectorization, and cosine similarity to match "
            "your questions against curated career and placement FAQs."
        )


def render_message(
    role: str, content: str, category: Optional[str] = None
) -> None:
    """Render a chat message bubble with an optional FAQ category badge."""
    avatar = ":material/person:" if role == "user" else ":material/smart_toy:"
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)
        if role == "assistant" and category:
            st.badge(category, icon=":material/folder:", color="violet")


def handle_user_query(matcher: FAQMatcher, query: str) -> None:
    """Display the user query, run FAQ matching, and save the exchange to history."""
    st.session_state.messages.append(
        {"role": "user", "content": query, "category": None}
    )
    render_message("user", query)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        try:
            with st.spinner("Finding the best answer..."):
                result = matcher.match(query)
            response_text = result["response"]
            matched_faq = result.get("faq")
            category = (
                matched_faq.get("category")
                if result.get("matched") and isinstance(matched_faq, dict)
                else None
            )
        except Exception as exc:
            response_text = (
                "Sorry, an unexpected error occurred while answering your question: "
                f"{exc}"
            )
            category = None

        st.markdown(response_text)
        if category:
            st.badge(category, icon=":material/folder:", color="violet")

    st.session_state.messages.append(
        {"role": "assistant", "content": response_text, "category": category}
    )


def main() -> None:
    """Configure and render the CareerMate Streamlit application."""
    st.set_page_config(
        page_title="CareerMate",
        page_icon=":material/school:",
        layout="centered",
    )

    initialize_session_state()

    try:
        matcher = get_matcher()
    except (FileNotFoundError, ValueError) as exc:
        st.error(
            f"Could not load the CareerMate FAQ dataset or matcher: {exc}",
            icon=":material/error:",
        )
        st.stop()
    except Exception as exc:
        st.error(
            f"Unexpected initialization error: {exc}",
            icon=":material/error:",
        )
        st.stop()

    faqs_by_category = build_category_questions(matcher.faqs)
    starter_questions = get_starter_questions(faqs_by_category)

    render_sidebar(faqs_by_category)

    st.title("CareerMate", icon=":material/school:")
    st.caption("Your Smart Career & Placement Assistant")
    st.write(
        "Get fast, practical answers on campus placements, internships, "
        "resumes, interviews, and technical career skills."
    )

    render_message("assistant", WELCOME_MESSAGE)

    for msg in st.session_state.messages:
        render_message(msg["role"], msg["content"], msg.get("category"))

    typed_prompt = st.chat_input(
        "Ask a career or placement question...",
        submit_mode="disable",
        key="chat_input",
    )

    suggestions_slot = st.empty()
    selected_starter: Optional[str] = None
    if not st.session_state.messages and not st.session_state.pending_prompt:
        with suggestions_slot.container():
            st.caption("Suggested career questions")
            selected_starter = st.pills(
                "Suggested career questions",
                starter_questions,
                label_visibility="collapsed",
                key="starter_pills",
            )

    active_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    if not active_prompt:
        active_prompt = typed_prompt or selected_starter

    if active_prompt:
        suggestions_slot.empty()
        handle_user_query(matcher, active_prompt)


if __name__ == "__main__":
    main()
