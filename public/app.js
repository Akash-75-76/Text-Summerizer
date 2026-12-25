const $ = (id) => document.getElementById(id);
const TRY = [
  `Riya: The client wants the payment page live by Friday
Kabir: Friday is tight. The refund flow still fails in testing
Riya: Can we ship without refunds first?
Kabir: Yes, if support handles refunds by hand for a week
Riya: Okay. I'll tell the client refunds come next Wednesday
Kabir: Then I'll finish the card tests tonight and deploy on Thursday evening
Riya: Great, ping me once it's up`,
  `Neha: Are we still going to Lonavala this weekend?
Arjun: Yes! I booked two rooms for Saturday night
Neha: Nice. Should we take the train or your car?
Arjun: My car is at the garage, so let's take the train
Neha: Okay. I'll buy the tickets today
Arjun: Perfect. I'll bring the speaker`,
  `Sleep is when the brain sorts what you learned during the day. Researchers who study memory have found that people who sleep after learning remember more the next morning than people who stay awake. A short nap of twenty minutes can also help you feel alert. Phones make it harder to fall asleep, because the bright screen tells the body that it is still daytime. Doctors suggest keeping the same bedtime every day and leaving the phone outside the bedroom.`,
];
const TURN = /^\s*([A-Z][\w .'-]{0,24}):\s+(.+)$/;
const words = (t) => (t.trim() ? t.trim().split(/\s+/).length : 0);

function count() {
  const n = words($("text").value);
  $("count").textContent = `${n} word${n === 1 ? "" : "s"}`;
}
$("text").oninput = count;

/** Shows the pasted text as chat bubbles, when it looks like a chat. */
function bubbles(on) {
  const lines = $("text").value.split("\n").filter((l) => l.trim()).map((l) => l.match(TURN));
  const isChat = on && lines.length > 1 && lines.every(Boolean);
  $("chat").hidden = $("edit").hidden = !isChat;
  $("text").hidden = isChat;
  if (!isChat) return;
  const people = [...new Set(lines.map((m) => m[1]))];
  $("chat").replaceChildren(
    ...lines.map(([, who, text], i) => {
      const p = document.createElement("p");
      p.className = people.indexOf(who) % 2 ? "right" : "left";
      if (lines[i - 1]?.[1] !== who) p.append(Object.assign(document.createElement("strong"), { textContent: who }));
      p.append(text);
      return p;
    }),
  );
}
$("edit").onclick = () => (bubbles(false), $("text").focus());

let turn = 0;
async function run() {
  const text = $("text").value.trim();
  if (words(text) < 8) {
    $("status").textContent = "Paste a little more text, at least a few lines.";
    return;
  }
  const mine = ++turn;
  bubbles(true);
  $("status").textContent = words(text) > 900 ? "Reading a long text, this takes a few seconds…" : "Reading…";
  $("summary").classList.add("busy");
  $("form").querySelector(".main").disabled = true;
  try {
    const res = await fetch("/summarize/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dialogue: text, length: new FormData($("form")).get("length") }),
    });
    if (!res.ok) throw new Error(res.status === 422 ? "This text is too long. Use up to 12,000 letters." : "The summary did not finish. Please try again in a minute.");
    const r = await res.json();
    if (mine !== turn) return;
    $("summary").textContent = r.summary;
    $("summary").className = "";
    $("saved").textContent = `${r.words_before} words became ${r.words_after}.`;
    $("after").hidden = false;
    $("status").textContent = "";
    if (matchMedia("(max-width: 860px)").matches) document.querySelector(".note").scrollIntoView({ block: "center", behavior: "smooth" });
  } catch (e) {
    if (mine === turn) $("status").textContent = e instanceof TypeError ? "No internet connection. Check it and try again." : e.message;
  } finally {
    if (mine === turn) {
      $("summary").classList.remove("busy");
      $("form").querySelector(".main").disabled = false;
    }
  }
}
$("form").onsubmit = (e) => (e.preventDefault(), run());
for (const b of document.querySelectorAll("[data-try]"))
  b.onclick = () => {
    $("text").value = TRY[b.dataset.try];
    count();
    run();
  };
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("summary").textContent);
    $("copy").textContent = "Copied";
  } catch {
    $("copy").textContent = "Select the text to copy it";
  }
  setTimeout(() => ($("copy").textContent = "Copy summary"), 2000);
};
count();
