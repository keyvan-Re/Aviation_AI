import json
import os
from contextlib import contextmanager

import bcrypt
import psycopg2
import psycopg2.errors
import streamlit as st


# ---------------------------------------------------------------------------
# Database connection
# The database lives on a hosted Postgres server (for example Neon), so the
# data is NOT lost when the app restarts. The address is kept in a secret
# named DATABASE_URL, never in the code.
# ---------------------------------------------------------------------------
def _db_url():
    try:
        url = st.secrets["DATABASE_URL"]
        if url:
            return url
    except Exception:
        pass  # no secrets file, or key missing: try the environment next

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Add it to Streamlit secrets "
            "(.streamlit/secrets.toml) or to your environment variables."
        )
    return url


@contextmanager
def db():
    """Open a connection, give a cursor, save on success, undo on error."""
    conn = psycopg2.connect(_db_url())
    try:
        with conn:  # commits if no error, rolls back if there is one
            with conn.cursor() as c:
                yield c
    finally:
        conn.close()


@st.cache_resource(show_spinner=False)
def init_db():
    """Create the tables once per server start (not on every click)."""
    with db() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS users (
                   username TEXT PRIMARY KEY,
                   password TEXT NOT NULL)"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS chats (
                   id SERIAL PRIMARY KEY,
                   username TEXT NOT NULL,
                   title TEXT NOT NULL,
                   is_archived INTEGER DEFAULT 0)"""
        )
        c.execute(
            "ALTER TABLE chats ADD COLUMN IF NOT EXISTS is_archived INTEGER DEFAULT 0"
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS messages (
                   id SERIAL PRIMARY KEY,
                   chat_id INTEGER NOT NULL,
                   role TEXT NOT NULL,
                   content TEXT NOT NULL,
                   sources TEXT)"""
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_chats_username ON chats (username)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages (chat_id)")


# --- User Auth Functions ---
def hash_password(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password, hashed):
    return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))


def add_user(username, password):
    try:
        with db() as c:
            c.execute(
                "INSERT INTO users (username, password) VALUES (%s, %s)",
                (username, hash_password(password)),
            )
        return True
    except psycopg2.errors.UniqueViolation:
        return False


def authenticate_user(username, password):
    with db() as c:
        c.execute("SELECT password FROM users WHERE username=%s", (username,))
        result = c.fetchone()
    if result and verify_password(password, result[0]):
        return True
    return False


# --- Chat & History Functions ---
def create_new_chat(username, title="New Chat"):
    with db() as c:
        c.execute(
            "INSERT INTO chats (username, title, is_archived) VALUES (%s, %s, 0) RETURNING id",
            (username, title),
        )
        chat_id = c.fetchone()[0]
    return chat_id


def get_user_chats(username):
    with db() as c:
        c.execute(
            "SELECT id, title FROM chats WHERE username=%s AND is_archived=0 ORDER BY id DESC",
            (username,),
        )
        return c.fetchall()


def get_archived_chats(username):
    with db() as c:
        c.execute(
            "SELECT id, title FROM chats WHERE username=%s AND is_archived=1 ORDER BY id DESC",
            (username,),
        )
        return c.fetchall()


def update_chat_title(chat_id, title):
    with db() as c:
        c.execute("UPDATE chats SET title=%s WHERE id=%s", (title, chat_id))


def delete_chat(chat_id):
    with db() as c:
        c.execute("DELETE FROM messages WHERE chat_id=%s", (chat_id,))
        c.execute("DELETE FROM chats WHERE id=%s", (chat_id,))


def archive_chat(chat_id):
    with db() as c:
        c.execute("UPDATE chats SET is_archived=1 WHERE id=%s", (chat_id,))


def save_message(chat_id, role, content, sources=None):
    sources_str = json.dumps(sources) if sources else "[]"
    with db() as c:
        c.execute(
            "INSERT INTO messages (chat_id, role, content, sources) VALUES (%s, %s, %s, %s)",
            (chat_id, role, content, sources_str),
        )


def get_chat_messages(chat_id):
    with db() as c:
        c.execute(
            "SELECT role, content, sources FROM messages WHERE chat_id=%s ORDER BY id ASC",
            (chat_id,),
        )
        msgs = c.fetchall()

    formatted_msgs = []
    for role, content, sources_str in msgs:
        formatted_msgs.append(
            {
                "role": role,
                "content": content,
                "sources": json.loads(sources_str or "[]"),
            }
        )
    return formatted_msgs


def delete_last_interaction(chat_id):
    """Delete the last 2 messages (the question and its answer)."""
    with db() as c:
        c.execute(
            """DELETE FROM messages WHERE id IN (
                   SELECT id FROM messages
                   WHERE chat_id=%s
                   ORDER BY id DESC LIMIT 2)""",
            (chat_id,),
        )


def show_login_page():
    st.title("System Login")
    tab1, tab2 = st.tabs(["Log In", "Register"])

    with tab1:
        st.subheader("Log In to Your Account")
        with st.form("login_form"):
            login_username = st.text_input("Username")
            login_password = st.text_input("Password", type="password")
            login_submitted = st.form_submit_button("Log In")

        if login_submitted:
            if authenticate_user(login_username.strip(), login_password):
                st.session_state.logged_in = True
                st.session_state.username = login_username.strip()
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with tab2:
        st.subheader("Create a New Account")
        with st.form("register_form"):
            reg_username = st.text_input("New Username")
            reg_password = st.text_input("Password", type="password")
            reg_password_confirm = st.text_input("Confirm Password", type="password")
            reg_submitted = st.form_submit_button("Register")

        if reg_submitted:
            if not reg_username.strip():
                st.error("Please enter a username.")
            elif reg_password != reg_password_confirm:
                st.error("Passwords do not match.")
            elif len(reg_password) < 6:
                st.warning("Password must be at least 6 characters long.")
            elif add_user(reg_username.strip(), reg_password):
                st.success("Account successfully created! You can now log in.")
            else:
                st.error("This username is already taken.")
