"""Streamlit frontend for AI music generation."""

import datetime

import streamlit as st

from music_generation.chain import generate_music_description
from music_generation.config import settings
from music_generation.generators.base import Duration, GeneratorBackend
from music_generation.generators.musicgen import MusicGenBackend
from music_generation.generators.suno import SunoBackend


def get_available_backends() -> dict[str, GeneratorBackend]:
    """Return all registered backends, marking availability."""
    backends = [MusicGenBackend(), SunoBackend()]
    return {b.name: b for b in backends}


def main():
    st.set_page_config(
        page_title="AI Music Generator",
        page_icon="🎵",
        layout="centered",
    )

    st.title("AI Music Generator")
    st.markdown("Generate music from text prompts, images, or both.")

    # --- Sidebar: Configuration ---
    with st.sidebar:
        st.header("Settings")

        backends = get_available_backends()
        backend_name = st.selectbox(
            "Generation Backend",
            options=list(backends.keys()),
            help="Choose local (MusicGen) or cloud (Suno API) generation.",
        )
        backend = backends[backend_name]

        if not backend.is_available():
            if isinstance(backend, SunoBackend):
                st.warning("Suno API key not set. Add `SUNO_API_KEY` to your `.env` file.")
            else:
                st.warning(f"{backend_name} is not available. Check dependencies.")

        duration = st.selectbox(
            "Duration",
            options=[Duration.SHORT, Duration.MEDIUM, Duration.FULL],
            format_func=lambda d: {
                Duration.SHORT: "30 seconds",
                Duration.MEDIUM: "1 minute",
                Duration.FULL: "Full song",
            }[d],
        )

        st.divider()
        st.caption("Powered by Claude + LangChain")

    # --- Main area: Input ---
    st.subheader("Input")

    col1, col2 = st.columns(2)

    with col1:
        user_prompt = st.text_area(
            "Describe the music you want",
            placeholder="e.g., A calm lo-fi beat for studying with soft piano and rain sounds",
            height=150,
        )

    with col2:
        uploaded_image = st.file_uploader(
            "Upload an image for inspiration",
            type=["png", "jpg", "jpeg", "webp"],
            help="The AI will analyze the mood, colors, and theme of the image.",
        )
        if uploaded_image:
            st.image(uploaded_image, caption="Uploaded image", use_container_width=True)

    # --- Validation ---
    has_input = bool(user_prompt) or uploaded_image is not None

    if not settings.anthropic_api_key:
        st.error("Anthropic API key not configured. Add `ANTHROPIC_API_KEY` to your `.env` file.")
        return

    # --- Generate button ---
    generate_clicked = st.button(
        "Generate Music",
        type="primary",
        disabled=not has_input,
        use_container_width=True,
    )

    if generate_clicked and has_input:
        # Step 1: Generate music description via LangChain + Claude
        with st.status("Analyzing input with Claude...", expanded=True) as status:
            image_bytes = None
            image_mime = "image/png"
            if uploaded_image:
                image_bytes = uploaded_image.getvalue()
                image_mime = uploaded_image.type or "image/png"

            try:
                music_description = generate_music_description(
                    user_prompt=user_prompt or None,
                    image_bytes=image_bytes,
                    image_mime_type=image_mime,
                )
                status.update(label="Analysis complete!", state="complete")
            except Exception as e:
                status.update(label="Analysis failed", state="error")
                st.error(f"Failed to generate music description: {e}")
                return

        # Show the generated description
        with st.expander("Generated Music Description", expanded=True):
            st.write(music_description)

        # Step 2: Generate audio
        if not backend.is_available():
            st.error(f"{backend_name} is not available. Please check configuration.")
            return

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = settings.output_dir / f"music_{timestamp}"

        with st.status(f"Generating audio with {backend_name}...", expanded=True) as status:
            try:
                result = backend.generate(
                    description=music_description,
                    duration=duration,
                    output_path=output_path,
                )
                status.update(label="Audio generated!", state="complete")
            except Exception as e:
                status.update(label="Generation failed", state="error")
                st.error(f"Failed to generate audio: {e}")
                return

        # Step 3: Display results
        st.subheader("Generated Music")

        st.audio(str(result.audio_path))

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Duration", f"{result.duration_seconds:.1f}s")
        with col_b:
            st.metric("Sample Rate", f"{result.sample_rate} Hz")

        # Download button
        with open(result.audio_path, "rb") as f:
            st.download_button(
                label="Download WAV",
                data=f.read(),
                file_name=result.audio_path.name,
                mime="audio/wav",
                use_container_width=True,
            )

        st.success(f"Saved to `{result.audio_path}`")


if __name__ == "__main__":
    main()
