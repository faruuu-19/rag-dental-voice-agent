from __future__ import annotations

import asyncio
import base64
import io
import unittest
import wave

from fastapi.testclient import TestClient

from asr_engine import ASRTranscript
from conversation_manager import ConversationService, new_session_memory
from llm_engine import LLMUnavailableError
from main import app
from state_machine import parse_preferred_datetime
from tts_engine import TTSAudio


class StubLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, system_prompt: str, history: list[dict], user_message: str) -> str:
        self.calls += 1
        raise LLMUnavailableError("stubbed for tests")


class CapturingLLM:
    def __init__(self, response: str = "We offer routine check-ups and cleanings. Would you like to book an appointment?") -> None:
        self.calls = 0
        self.last_system_prompt = ""
        self.last_history: list[dict] = []
        self.last_user_message = ""
        self.response = response

    async def chat(self, system_prompt: str, history: list[dict], user_message: str) -> str:
        self.calls += 1
        self.last_system_prompt = system_prompt
        self.last_history = list(history)
        self.last_user_message = user_message
        return self.response


class StubASR:
    def __init__(self, transcript_text: str = "I want to book an appointment") -> None:
        self.transcript_text = transcript_text
        self.byte_calls: list[bytes] = []
        self.base64_calls: list[str] = []

    async def transcribe_base64_audio(
        self,
        encoded_audio: str,
        audio_format: str = "wav",
        sample_rate: int | None = None,
        channels: int = 1,
    ) -> ASRTranscript:
        self.base64_calls.append(encoded_audio)
        return ASRTranscript(text=self.transcript_text, duration_seconds=0.42, model="stub-asr")

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        audio_format: str = "wav",
        sample_rate: int | None = None,
        channels: int = 1,
    ) -> ASRTranscript:
        self.byte_calls.append(audio_bytes)
        return ASRTranscript(text=self.transcript_text, duration_seconds=0.42, model="stub-asr")

    async def health(self) -> dict:
        return {"available": True, "model": "stub-asr", "loaded": True}


class StubTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def synthesize(self, text: str) -> TTSAudio:
        self.calls.append(text)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x00\x00" * 2205)
        return TTSAudio(audio_bytes=buffer.getvalue(), sample_rate=22050, model="stub-voice")

    async def health(self) -> dict:
        return {"available": True, "backend": "stub", "model": "stub-voice"}


class DialogueFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.llm = StubLLM()
        self.service = ConversationService(llm=self.llm, use_llm_for_general=False)
        self.session = new_session_memory()

    def ask(self, message: str) -> str:
        return asyncio.run(self.service.reply(self.session, message)).text

    def test_booking_happy_path(self) -> None:
        self.assertIn("full name", self.ask("I want to book an appointment").lower())
        self.assertIn("type of appointment", self.ask("Maria Gonzalez").lower())
        self.assertIn("date and time", self.ask("routine check-up").lower())
        self.assertIn("email address or phone number", self.ask("Thursday at 10 AM").lower())
        self.assertIn("should i book it", self.ask("maria@example.com").lower())
        self.assertIn("appointment is confirmed", self.ask("yes").lower())

    def test_invalid_time_is_rejected(self) -> None:
        self.ask("book me an appointment")
        self.ask("John Smith")
        self.ask("filling")
        reply = self.ask("Sunday at 3 PM")
        self.assertIn("closed on sundays", reply.lower())

    def test_first_booking_message_keeps_invalid_time_context(self) -> None:
        reply = self.ask("I want to book an appointment for Monday at 4 AM")
        self.assertIn("open monday to friday", reply.lower())
        self.assertIn("full name", reply.lower())

    def test_braces_phrase_starts_booking_flow(self) -> None:
        reply = self.ask("I need braces and want to start treatment")
        self.assertIn("full name", reply.lower())

    def test_name_capture_ignores_extra_time_phrase(self) -> None:
        self.ask("I want to book an appointment")
        reply = self.ask("My name is Dua Fatma and the time is Thursday at 2 PM")
        self.assertIn("type of appointment", reply.lower())
        reply = self.ask("orthodontic consultation")
        self.assertIn("email address or phone number", reply.lower())
        self.assertEqual(self.session.get_entity("name"), "Dua Fatma")
        self.assertIsNotNone(self.session.get_entity("appointment_datetime"))
        self.assertIsNone(self.session.get_entity("pending_appointment_datetime"))

    def test_name_capture_stops_before_following_booking_phrase(self) -> None:
        self.ask("I want to book an appointment")
        reply = self.ask("My name is Maria, I'm telling you I want to book an appointment for orthodontic care")
        self.assertIn("date and time", reply.lower())
        self.assertEqual(self.session.get_entity("name"), "Maria")
        self.assertEqual(self.session.get_entity("appointment_type"), "orthodontic consultation")

    def test_casual_turns_keep_context_during_active_booking(self) -> None:
        self.ask("I want to book an appointment")
        reply = self.ask("okay").lower()
        self.assertIn("full name", reply)

        self.ask("Maria Gonzalez")
        repeat_reply = self.ask("what were we doing?").lower()
        self.assertIn("appointment type", repeat_reply)

        bye_reply = self.ask("bye").lower()
        self.assertIn("continue", bye_reply)

    def test_cancellation_uses_the_booked_appointment_from_session_memory(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Amna Hameed")
        self.ask("routine check-up")
        self.ask("Monday at 3 PM")
        self.ask("amna@example.com")
        self.ask("yes")

        self.ask("I want to cancel an appointment")
        reply = self.ask("Amna Hameed")
        self.assertIn("routine check-up", reply.lower())
        self.assertIn("monday at 3:00 pm", reply.lower())

        cancel_reply = self.ask("yes").lower()
        if "late cancellation fee" in cancel_reply:
            cancel_reply = self.ask("yes").lower()
        self.assertIn("has been cancelled", cancel_reply)
        self.assertEqual(self.session.entities["appointments"][0]["status"], "cancelled")

    def test_cancellation_can_reuse_same_name_reference(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("My name is Dua Fatma and the time is Thursday at 2 PM")
        self.ask("orthodontic consultation")
        self.ask("dua@example.com")
        self.ask("yes")

        self.ask("I want to cancel an appointment")
        reply = self.ask("It's under the same name I just used")
        self.assertIn("orthodontic consultation", reply.lower())

    def test_overlapping_slot_is_rejected(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Amna Hameed")
        self.ask("cleaning")
        self.ask("Monday at 2 PM")
        self.ask("amna@example.com")
        self.ask("yes")

        self.ask("I want to book an appointment")
        self.ask("Amna Hameed")
        self.ask("root canal")
        reply = self.ask("Monday at 2 PM")
        self.assertIn("overlaps with another appointment", reply.lower())

    def test_reschedule_uses_memory_and_checks_conflicts(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Amna Hameed")
        self.ask("cleaning")
        self.ask("Monday at 2 PM")
        self.ask("amna@example.com")
        self.ask("yes")

        self.ask("I want to book an appointment")
        self.ask("Amna Hameed")
        self.ask("routine check-up")
        self.ask("Monday at 4 PM")
        self.ask("amna@example.com")
        self.ask("yes")

        self.ask("I want to reschedule my appointment")
        confirm_reply = self.ask("Amna Hameed")
        self.assertIn("multiple appointments", confirm_reply.lower())
        self.assertIn("routine check-up", self.ask("routine check-up").lower())
        self.assertIn("what new date and time", self.ask("yes").lower())
        conflict_reply = self.ask("Monday at 2 PM")
        self.assertIn("overlaps with another appointment", conflict_reply.lower())

    def test_modify_contact_reuses_existing_booking(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Maria Gonzalez")
        self.ask("orthodontic consultation")
        self.ask("Thursday at 10 AM")
        self.ask("maria@example.com")
        self.ask("yes")

        reply = self.ask("Could you please update the email account that you booked the appointment under to maria.new@example.com")
        self.assertIn("should i update the contact", reply.lower())
        self.assertIn("maria.new@example.com", reply.lower())

        confirm_reply = self.ask("yes").lower()
        self.assertIn("updated the contact", confirm_reply)
        self.assertEqual(self.session.entities["appointments"][0]["contact"], "maria.new@example.com")

    def test_deep_whitening_alias_maps_to_teeth_whitening(self) -> None:
        self.ask("I want to book an appointment")
        reply = self.ask("deep whitening").lower()
        self.assertIn("date and time", reply)
        self.assertEqual(self.session.get_entity("appointment_type"), "teeth whitening")

    def test_repeat_details_and_name_followups_use_session_memory(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Maria Gonzalez")
        self.ask("orthodontic consultation")
        self.ask("Thursday at 10 AM")
        self.ask("maria@example.com")
        self.ask("yes")

        details_reply = self.ask("repeat the details once").lower()
        self.assertIn("orthodontic consultation", details_reply)
        self.assertIn("maria gonzalez", details_reply)
        self.assertIn("maria@example.com", details_reply)

        name_reply = self.ask("under what name was this appointment booked?").lower()
        self.assertIn("maria gonzalez", name_reply)

    def test_structured_memory_keeps_patient_context_after_recent_history_rolls(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Maria Gonzalez")
        self.ask("orthodontic consultation")
        self.ask("Thursday at 10 AM")
        self.ask("maria@example.com")
        self.ask("yes")

        self.ask("repeat the details once")
        self.ask("under what name was this appointment booked?")
        self.ask("what email is on file?")
        self.ask("What services do you offer?")
        self.ask("Can you recommend a restaurant nearby?")

        self.assertEqual(self.session.window_size, 8)
        self.assertLessEqual(len(self.session.history), self.session.window_size)
        self.assertEqual(self.session.long_term_memory["patient_profile"]["primary_name"], "Maria Gonzalez")
        self.assertEqual(self.session.long_term_memory["patient_profile"]["primary_contact"], "maria@example.com")
        self.assertIn("orthodontic consultation", self.session.long_term_memory["service_history"])
        self.assertIn("known patient: maria gonzalez", self.session.conversation_summary.lower())

    def test_booking_can_reuse_same_contact_from_memory(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Maria Gonzalez")
        self.ask("orthodontic consultation")
        self.ask("Thursday at 10 AM")
        self.ask("maria@example.com")
        self.ask("yes")

        self.ask("I want to book another appointment")
        self.ask("same name")
        self.ask("cleaning")
        reply = self.ask("Friday at 11 AM")
        self.assertIn("email address or phone number", reply.lower())

        confirm = self.ask("use the same email as before").lower()
        self.assertIn("maria@example.com", confirm)

    def test_bye_after_booking_does_not_drop_context_into_out_of_scope(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Maria Gonzalez")
        self.ask("orthodontic consultation")
        self.ask("Thursday at 10 AM")
        self.ask("maria@example.com")
        self.ask("yes")

        reply = self.ask("bye").lower()
        self.assertIn("goodbye", reply)
        self.assertIn("still on the schedule", reply)

    def test_repeat_my_appointment_details_works_after_closing_turn(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Amna")
        self.ask("teeth whitening")
        self.ask("Monday at 4 PM")
        self.ask("03141675")
        self.ask("yes")
        self.ask("No thank you")

        reply = self.ask("repeat my appointment details").lower()
        self.assertIn("teeth whitening", reply)
        self.assertIn("monday at 4:00 pm", reply)

    def test_rip_keyword_with_appointment_details_still_repeats_booking(self) -> None:
        self.ask("I want to book an appointment")
        self.ask("Amna")
        self.ask("teeth whitening")
        self.ask("Monday at 4 PM")
        self.ask("03141675")
        self.ask("yes")

        reply = self.ask("can you rip all my details of my appointment").lower()
        self.assertIn("teeth whitening", reply)
        self.assertIn("03141675", reply)

    def test_spoken_datetime_variants_are_parsed(self) -> None:
        self.assertIsNotNone(parse_preferred_datetime("Monday at 4 p.m."))
        self.assertIsNotNone(parse_preferred_datetime("Monday 4th, AM"))
        self.assertIsNotNone(parse_preferred_datetime("Monday four pm"))
        inferred = parse_preferred_datetime("Monday at 4")
        self.assertIsNotNone(inferred)
        self.assertEqual(inferred.hour, 16)

    def test_general_llm_prompt_uses_compact_memory_plus_short_recent_history(self) -> None:
        llm = CapturingLLM()
        service = ConversationService(llm=llm, use_llm_for_general=True, llm_history_turns=2)
        session = new_session_memory()

        for message in [
            "I want to book an appointment",
            "Maria Gonzalez",
            "orthodontic consultation",
            "Thursday at 10 AM",
            "maria@example.com",
            "yes",
        ]:
            asyncio.run(service.reply(session, message))

        reply = asyncio.run(service.reply(session, "What services do you offer?")).text

        self.assertIn("routine check-ups", reply.lower())
        self.assertEqual(llm.calls, 1)
        self.assertIn("Working memory and long-term memory snapshot".lower(), llm.last_system_prompt.lower())
        self.assertIn("memory_summary:", llm.last_system_prompt)
        self.assertIn("Maria Gonzalez", llm.last_system_prompt)
        self.assertLessEqual(len(llm.last_history), 4)

    def test_contextual_general_follow_up_uses_llm_without_losing_thread(self) -> None:
        llm = CapturingLLM(response="We are open on Saturday from 9:00 AM to 12:30 PM. Would you like to book an appointment?")
        service = ConversationService(llm=llm, use_llm_for_general=True, llm_history_turns=2)
        session = new_session_memory()

        first_reply = asyncio.run(service.reply(session, "What are your hours?")).text
        second_reply = asyncio.run(service.reply(session, "What about Saturday?")).text

        self.assertIn("monday to friday", first_reply.lower())
        self.assertIn("saturday", second_reply.lower())
        self.assertEqual(llm.calls, 1)
        self.assertEqual(llm.last_user_message, "What about Saturday?")

    def test_out_of_scope_redirect(self) -> None:
        reply = self.ask("Can you recommend a restaurant nearby?")
        self.assertIn("can only assist", reply.lower())
        self.assertEqual(self.llm.calls, 0)

    def test_clinic_info_fallback_skips_llm_call(self) -> None:
        reply = self.ask("What services do you offer?")
        self.assertIn("routine check-ups", reply.lower())
        self.assertEqual(self.llm.calls, 0)


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original_service = app.state.service
        self.original_asr = app.state.asr
        self.original_tts = app.state.tts
        self.stub_llm = StubLLM()
        self.stub_asr = StubASR()
        self.stub_tts = StubTTS()
        app.state.service = ConversationService(llm=self.stub_llm, use_llm_for_general=False)
        app.state.asr = self.stub_asr
        app.state.tts = self.stub_tts
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.state.service = self.original_service
        app.state.asr = self.original_asr
        app.state.tts = self.original_tts

    def test_chat_endpoint_is_stateless(self) -> None:
        session = self.client.post("/sessions").json()["session"]
        response = self.client.post("/chat", json={"message": "I want to book an appointment", "session": session})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("session", payload)
        self.assertEqual(payload["session"]["session_id"], session["session_id"])
        self.assertGreater(len(payload["session"]["history"]), 0)
        self.assertIn("conversation_summary", payload["session"])
        self.assertIn("long_term_memory", payload["session"])
        self.assertIn("timings", payload)
        self.assertEqual(payload["input_mode"], "text")

    def test_chat_endpoint_accepts_audio(self) -> None:
        session = self.client.post("/sessions").json()["session"]
        encoded_audio = base64.b64encode(b"fake wav bytes").decode("ascii")
        response = self.client.post("/chat", json={"audio": encoded_audio, "audio_format": "wav", "session": session})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["input_mode"], "audio")
        self.assertEqual(payload["transcript"], "I want to book an appointment")

    def test_chat_endpoint_can_include_voice_reply(self) -> None:
        session = self.client.post("/sessions").json()["session"]
        response = self.client.post(
            "/chat",
            json={"message": "I want to book an appointment", "voice_reply": True, "session": session},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["audio_reply"])
        self.assertEqual(payload["audio_reply_format"], "wav")
        self.assertEqual(payload["audio_reply_sample_rate"], 22050)
        self.assertEqual(payload["tts_model"], "stub-voice")
        self.assertIn("tts_s", payload["timings"])
        self.assertEqual(len(self.stub_tts.calls), 1)

    def test_websocket_streaming(self) -> None:
        with self.client.websocket_connect("/ws/chat") as websocket:
            session_message = websocket.receive_json()
            self.assertEqual(session_message["type"], "session")
            websocket.send_json({"message": "I want to book an appointment", "session": session_message["session"]})
            start = websocket.receive_json()
            self.assertEqual(start["type"], "start")
            self.assertEqual(start["input_mode"], "text")
            deltas = []
            while True:
                event = websocket.receive_json()
                if event["type"] == "delta":
                    deltas.append(event["content"])
                if event["type"] == "end":
                    self.assertTrue("".join(deltas).strip())
                    self.assertIn("session", event)
                    self.assertEqual(event["input_mode"], "text")
                    break

    def test_websocket_accepts_single_audio_message(self) -> None:
        with self.client.websocket_connect("/ws/chat") as websocket:
            session_message = websocket.receive_json()
            websocket.send_json({
                "audio": base64.b64encode(b"audio one shot").decode("ascii"),
                "audio_format": "wav",
                "voice_reply": True,
                "session": session_message["session"],
            })
            buffered = websocket.receive_json()
            self.assertEqual(buffered["type"], "audio_buffered")
            transcript = websocket.receive_json()
            self.assertEqual(transcript["type"], "transcript")
            self.assertEqual(transcript["text"], "I want to book an appointment")
            start = websocket.receive_json()
            self.assertEqual(start["type"], "start")
            self.assertEqual(start["input_mode"], "audio")
            while True:
                event = websocket.receive_json()
                if event["type"] == "end":
                    self.assertEqual(event["input_mode"], "audio")
                    self.assertEqual(event["transcript"], "I want to book an appointment")
                    voice = websocket.receive_json()
                    self.assertEqual(voice["type"], "voice")
                    self.assertTrue(voice["available"])
                    self.assertEqual(voice["audio_format"], "wav")
                    self.assertEqual(voice["sample_rate"], 22050)
                    self.assertIn("total_to_voice_s", voice["timings"])
                    break

    def test_websocket_buffers_audio_chunks_until_final_chunk(self) -> None:
        with self.client.websocket_connect("/ws/chat") as websocket:
            session_message = websocket.receive_json()
            websocket.send_json({
                "audio": base64.b64encode(b"abc").decode("ascii"),
                "audio_format": "wav",
                "is_final": False,
                "stream_id": "mic-1",
                "session": session_message["session"],
            })
            buffered = websocket.receive_json()
            self.assertEqual(buffered["type"], "audio_buffered")
            self.assertFalse(buffered["is_final"])

            websocket.send_json({
                "audio": base64.b64encode(b"def").decode("ascii"),
                "audio_format": "wav",
                "is_final": True,
                "stream_id": "mic-1",
                "session": session_message["session"],
            })
            final_buffered = websocket.receive_json()
            self.assertEqual(final_buffered["type"], "audio_buffered")
            self.assertTrue(final_buffered["is_final"])
            transcript = websocket.receive_json()
            self.assertEqual(transcript["type"], "transcript")
            self.assertEqual(self.stub_asr.byte_calls[-1], b"abcdef")
            start = websocket.receive_json()
            self.assertEqual(start["type"], "start")
            while True:
                event = websocket.receive_json()
                if event["type"] == "end":
                    self.assertEqual(event["input_mode"], "audio")
                    break

    def test_websocket_can_finalize_buffered_audio_without_a_last_audio_chunk(self) -> None:
        with self.client.websocket_connect("/ws/chat") as websocket:
            session_message = websocket.receive_json()
            websocket.send_json({
                "audio": base64.b64encode(b"abc").decode("ascii"),
                "audio_format": "pcm_s16le",
                "sample_rate": 16000,
                "channels": 1,
                "is_final": False,
                "stream_id": "mic-finalize",
                "session": session_message["session"],
            })
            buffered = websocket.receive_json()
            self.assertEqual(buffered["type"], "audio_buffered")

            websocket.send_json({
                "stream_id": "mic-finalize",
                "is_final": True,
                "session": session_message["session"],
            })
            final_buffered = websocket.receive_json()
            self.assertEqual(final_buffered["type"], "audio_buffered")
            transcript = websocket.receive_json()
            self.assertEqual(transcript["type"], "transcript")
            self.assertEqual(self.stub_asr.byte_calls[-1], b"abc")
            start = websocket.receive_json()
            self.assertEqual(start["type"], "start")
            while True:
                event = websocket.receive_json()
                if event["type"] == "end":
                    self.assertEqual(event["input_mode"], "audio")
                    break


if __name__ == "__main__":
    unittest.main()
