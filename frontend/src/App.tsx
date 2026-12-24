import { useState, useRef, useEffect } from "react";
import {
  AudioLines,
  ArrowRight,
  Clock3,
  Mic,
  Send,
  Pause,
  Square,
  Sun,
  Ear,
  HeartHandshake,
  RotateCcw,
  Volume2,
  ShieldCheck,
  X,
  MessageCircle,
} from "lucide-react";

type Assessment = {
  category: string;
  rating: string;
  observation: string;
  evidence_turns?: number[];
};
type Report = {
  summary: string;
  assessments?: Assessment[];
  strengths?: string[];
  improvements?: string[];
  suggested_response?: {
    turn_number: number;
    suggested_message: string;
    explanation: string;
  };
};
type Phase = "ready" | "active" | "paused" | "check_in" | "terminated";
type Reply = {
  session_id: string;
  status: Phase;
  response_text?: string;
  message?: string;
  response_source?: string;
  audio_base64?: string;
  transcription?: string;
  fallback_reason?: string;
  feedback?: { report?: Report };
  requires_trainer?: boolean;
};
type Line = { name: string; text: string };
const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
const origin = (
  import.meta.env.VITE_API_URL || (local ? "http://127.0.0.1:8000" : "https://simai-margaret-api.onrender.com")
).replace(/\/+$/, "");
const api = origin + "/api/v1/sessions";
const protectedDemo = !local || !!import.meta.env.VITE_API_URL;
const clock = (s: number) =>
  [Math.floor(s / 60), s % 60].map((x) => String(x).padStart(2, "0")).join(":");
const label = (s: string) => s.replaceAll("_", " ");

function Feedback({ report }: { report: Report }) {
  const tip = report.suggested_response;
  return (
    <>
      <h2>Session feedback</h2>
      <p>{report.summary}</p>
      {report.assessments?.map((a) => (
        <section key={a.category}>
          <b>{label(a.category)}</b>
          <em>{label(a.rating)}</em>
          <p>{a.observation}</p>
          {!!a.evidence_turns?.length && (
            <small>Turns {a.evidence_turns.join(", ")}</small>
          )}
        </section>
      ))}
      {report.strengths?.length ? (
        <>
          <h3>What worked</h3>
          {report.strengths.map((s) => (
            <p key={s}>{s}</p>
          ))}
        </>
      ) : null}
      {report.improvements?.length ? (
        <>
          <h3>Next time</h3>
          {report.improvements.map((s) => (
            <p key={s}>{s}</p>
          ))}
        </>
      ) : null}
      {tip && (
        <section>
          <b>Try this on turn {tip.turn_number}</b>
          <p>“{tip.suggested_message}”</p>
          {tip.explanation}
        </section>
      )}
    </>
  );
}

export default function App() {
  const [phase, setPhase] = useState<Phase>("ready");
  const [id, setId] = useState("");
  const [lines, setLines] = useState<Line[]>([]);
  const [code, setCode] = useState("");
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [note, setNote] = useState("");
  const [report, setReport] = useState<Report>();
  const [elapsed, setElapsed] = useState(0);
  const [recording, setRecording] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [replay, setReplay] = useState(false);
  const player = useRef<HTMLAudioElement | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const timer = useRef(0);
  const feed = useRef<HTMLDivElement>(null);
  const locked = useRef(false);
  const live = phase === "active" || phase === "check_in";
  const ended = phase === "terminated";
  const ready = phase === "ready";
  useEffect(() => {
    if (!live) return;
    const tick = window.setInterval(() => setElapsed((t) => t + 1), 1000);
    return () => clearInterval(tick);
  }, [live]);
  useEffect(() => {
    const box = feed.current;
    if (box) box.scrollTop = ended ? 0 : box.scrollHeight;
  }, [lines, busy, ended, recording]);
  useEffect(
    () => () => {
      window.clearTimeout(timer.current);
      const r = recorder.current;
      if (r) {
        r.onstop = null;
        r.stream.getTracks().forEach((t) => t.stop());
      }
      player.current?.pause();
    },
    [],
  );
  function silence() {
    const a = player.current;
    if (a) {
      a.onended = null;
      a.pause();
    }
    player.current = null;
    setSpeaking(false);
    setReplay(false);
  }
  async function play(a: HTMLAudioElement) {
    try {
      a.currentTime = 0;
      await a.play();
      if (player.current === a) setSpeaking(true);
    } catch {
      if (player.current === a)
        setNote("Select Replay to listen to this response.");
    }
  }
  async function send(action: string, body?: string | FormData) {
    if (locked.current) return;
    locked.current = true;
    silence();
    setError("");
    setNote("");
    setBusy(
      action === "end"
        ? "Preparing feedback…"
        : action === "pause"
          ? "Pausing…"
          : action === "start"
            ? "Starting…"
            : action === "audio"
              ? "Processing recording…"
              : "Waiting for a response…",
    );
    try {
      const text = typeof body === "string";
      const res = await fetch(
        action === "start" ? api : api + "/" + id + "/" + action,
        {
          method: "POST",
          headers: {
            ...(text ? { "Content-Type": "application/json" } : {}),
            ...(code ? { "X-Demo-Code": code.trim() } : {}),
          },
          redirect: "error",
          body: text ? JSON.stringify({ message: body }) : body,
          signal: AbortSignal.timeout(90000),
        },
      );
      if (!res.ok) {
        const data = await res.json().catch(() => null);
        setError(
          typeof data?.detail === "string"
            ? data.detail
            : "Request failed (" + res.status + "). Please try again.",
        );
        return;
      }
      const data: Reply = await res.json();
      setId(data.session_id);
      setPhase(data.status);
      if (action === "start") return;
      const updates: Line[] = [];
      const system =
        data.response_source === "system" ||
        action === "pause" ||
        action === "end";
      if (!system && (text || data.transcription))
        updates.push({ name: "You", text: text ? body : data.transcription! });
      if (text) setDraft("");
      const answer = data.response_text || data.message || "";
      if (answer)
        updates.push({
          name: system ? "Simulation" : "Margaret",
          text: answer,
        });
      setLines((prev) => [...prev, ...updates]);
      if (data.status === "terminated") {
        setReport(data.feedback?.report);
        return;
      }
      if (!system && data.audio_base64) {
        const a = new Audio("data:audio/wav;base64," + data.audio_base64);
        player.current = a;
        a.onended = () => setSpeaking(false);
        setReplay(true);
        void play(a);
      } else if (data.fallback_reason)
        setNote("Text reply · " + label(data.fallback_reason));
    } catch {
      setError(
        "Could not reach the simulation. Check the connection and try again.",
      );
    } finally {
      locked.current = false;
      setBusy("");
    }
  }
  function stop(cancel = false) {
    window.clearTimeout(timer.current);
    const r = recorder.current;
    if (!r) return;
    if (cancel) r.onstop = null;
    if (r.state === "recording") r.stop();
    r.stream.getTracks().forEach((t) => t.stop());
    recorder.current = null;
    setRecording(false);
  }
  async function record() {
    if (recording) {
      stop();
      return;
    }
    if (locked.current) return;
    silence();
    setError("");
    setBusy("Waiting for microphone…");
    let stream: MediaStream | undefined;
    try {
      if (
        !window.MediaRecorder ||
        !MediaRecorder.isTypeSupported("audio/webm")
      ) {
        setError("Use Chrome or Edge for WebM audio, or type your message.");
        return;
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const r = new MediaRecorder(stream, { mimeType: "audio/webm" });
      const chunks: Blob[] = [];
      r.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      r.onstop = () => {
        r.stream.getTracks().forEach((t) => t.stop());
        setRecording(false);
        if (!chunks.length) {
          setError("No audio recorded. Please try again.");
          return;
        }
        const form = new FormData();
        form.append(
          "audio",
          new Blob(chunks, { type: "audio/webm" }),
          "turn.webm",
        );
        void send("audio", form);
      };
      r.onerror = () => {
        stop(true);
        setError("Recording interrupted. Please try again.");
      };
      r.start();
      recorder.current = r;
      setRecording(true);
      timer.current = window.setTimeout(() => stop(), 55000);
    } catch {
      stream?.getTracks().forEach((t) => t.stop());
      setError("Allow microphone access in Chrome or type a message.");
    } finally {
      setBusy("");
    }
  }
  return (
    <>
      <header>
        <div className="brand">
          <AudioLines />
          SimAI
        </div>
        <span>Communication practice</span>
        <small>
          <ShieldCheck size={17} /> Fictional scenario
        </small>
      </header>
      <main>
        <aside>
          <img
            src="/margaret.webp"
            alt="Illustrated portrait of Margaret Wilson"
          />
          <div className="caption">
            <div className="tag">
              {speaking
                ? "Speaking"
                : recording
                  ? "Listening"
                  : ready
                    ? "Meet your resident"
                    : ended
                      ? "Session complete"
                      : label(phase)}
            </div>
            <h2>Margaret Wilson</h2>82 years old · Retired teacher
          </div>
        </aside>
        <article>
          {ready ? (
            <div className="intro">
              <div className="eyebrow">
                <Sun size={20} /> Morning care
              </div>
              <h1>
                Helping Margaret
                <br />
                with her shower
              </h1>
              <p>
                Margaret is enjoying her morning tea. She has mild memory loss
                and feels unsure about having a shower today.
              </p>
              <div className="hint">
                <Ear />
                Listen for what worries her.
              </div>
              <div className="hint">
                <HeartHandshake />
                Ask permission and respect her decision.
              </div>
              {protectedDemo && (
                <label className="access">
                  Demo access code
                  <input
                    type="password"
                    autoComplete="off"
                    value={code}
                    onChange={(e) => setCode(e.target.value)}
                    placeholder="Provided by the presenter"
                  />
                </label>
              )}
              {!origin && (
                <p role="alert">Set VITE_API_URL and rebuild the frontend.</p>
              )}
              <button
                disabled={!origin || !!busy || (protectedDemo && !code.trim())}
                onClick={() => send("start")}
              >
                {busy || "Start conversation"}
                <ArrowRight />
              </button>
              <small>
                Use fictional details only. Speech and text may be processed by
                external AI services.
              </small>
            </div>
          ) : (
            <>
              <nav>
                <strong>
                  <MessageCircle size={19} />{" "}
                  {ended ? "Review" : "Conversation"}
                </strong>
                <small>
                  <Clock3 size={16} />
                  {clock(elapsed)}
                </small>
              </nav>
              <div className="feed" ref={feed} aria-live="polite">
                {ended && report ? (
                  <Feedback report={report} />
                ) : (
                  <>
                    {!lines.length && (
                      <div className="empty">
                        <AudioLines size={42} />
                        <h2>Say hello to Margaret</h2>Introduce yourself and ask
                        how she feels.
                      </div>
                    )}
                    {lines.map((l, i) => (
                      <div key={i} className={"line " + l.name}>
                        <b>{l.name}</b>
                        {l.text}
                      </div>
                    ))}
                    {busy && <small>{busy}</small>}
                    {note && <small>{note}</small>}
                    {replay && (
                      <button
                        className="ghost"
                        onClick={() => {
                          const a = player.current;
                          if (a) {
                            if (speaking) {
                              a.pause();
                              setSpeaking(false);
                            } else void play(a);
                          }
                        }}
                      >
                        <Volume2 />
                        {speaking ? "Stop audio" : "Replay"}
                      </button>
                    )}
                  </>
                )}
              </div>
              {phase === "check_in" && (
                <strong>Please answer the check-in before continuing.</strong>
              )}
              {live && (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (draft.trim() && !busy && !recording)
                      void send("text", draft.trim());
                  }}
                >
                  <button
                    type="button"
                    className={recording ? "red" : ""}
                    onClick={record}
                    disabled={!!busy}
                    aria-label={recording ? "Stop and send" : "Start recording"}
                  >
                    {recording ? <Square /> : <Mic />}
                  </button>
                  {recording ? (
                    <>
                      <strong>Recording · Stop to send</strong>
                      <button
                        className="ghost"
                        type="button"
                        aria-label="Discard recording"
                        onClick={() => stop(true)}
                      >
                        <X />
                      </button>
                    </>
                  ) : (
                    <>
                      <input
                        aria-label="Message"
                        placeholder="Type or use the microphone"
                        maxLength={2000}
                        disabled={!!busy}
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                      />
                      <button
                        className="ghost"
                        aria-label="Send"
                        disabled={!!busy || !draft.trim()}
                      >
                        <Send />
                      </button>
                    </>
                  )}
                </form>
              )}
              {phase === "paused" && (
                <p>
                  Speak with your trainer. You can end this session for
                  feedback.
                </p>
              )}
              <footer>
                {ended ? (
                  <button onClick={() => window.location.reload()}>
                    <RotateCcw />
                    New practice
                  </button>
                ) : (
                  <>
                    {live && (
                      <button
                        className="ghost"
                        disabled={!!busy || recording}
                        onClick={() => {
                          if (
                            window.confirm(
                              "Pause this session? You can end it for feedback, but cannot resume it.",
                            )
                          )
                            void send("pause");
                        }}
                      >
                        <Pause />
                        Pause
                      </button>
                    )}
                    <button
                      disabled={!!busy || recording}
                      className="ghost end"
                      onClick={() => send("end")}
                    >
                      End session <ArrowRight />
                    </button>
                  </>
                )}
              </footer>
            </>
          )}
          {error && <div role="alert">{error}</div>}
        </article>
      </main>
    </>
  );
}
