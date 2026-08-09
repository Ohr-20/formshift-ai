const form = document.querySelector('#plan-form');
const results = document.querySelector('#results');
const minutes = form.elements.minutes;
const minutesOutput = document.querySelector('#minutes-output');
const errorBox = document.querySelector('#form-error');
const themeToggle = document.querySelector('#theme-toggle');

function syncTheme() {
  const dark = document.documentElement.dataset.theme === 'dark';
  themeToggle.textContent = dark ? '☀' : '☾';
  themeToggle.setAttribute('aria-label', dark ? 'Use light mode' : 'Use dark mode');
  document.querySelector('meta[name="theme-color"]').content = dark ? '#0b0e0a' : '#f3f1e9';
}

themeToggle.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  localStorage.setItem('formshift-theme', next);
  syncTheme();
});
syncTheme();

minutes.addEventListener('input', () => { minutesOutput.value = minutes.value; });
document.querySelector('#edit-plan').addEventListener('click', () => {
  document.querySelector('#planner').scrollIntoView({ behavior: 'smooth' });
});

function payloadFromForm() {
  const fd = new FormData(form);
  const keys = ['age', 'height_cm', 'weight_kg', 'days', 'minutes', 'sleep', 'stress', 'soreness', 'steps', 'meals'];
  const data = Object.fromEntries(fd.entries());
  keys.forEach(k => data[k] = Number(data[k]));
  data.equipment = fd.getAll('equipment');
  data.adult_confirmation = fd.has('adult_confirmation');
  return data;
}

function showPlan(data) {
  document.querySelector('#result-name').textContent = `${data.profile.name}'s`;
  document.querySelector('#readiness-value').textContent = data.readiness;
  document.querySelector('#readiness-label').textContent = data.readiness_label;
  document.querySelector('#adherence-value').textContent = `${data.decision.adherence_probability}%`;
  document.querySelector('#progress-value').textContent = data.decision.predicted_progress;
  document.querySelector('#intensity-value').textContent = data.decision.intensity;
  document.querySelector('#weekly-sets').textContent = data.decision.weekly_sets;
  document.querySelector('#cardio-minutes').textContent = data.decision.cardio_minutes;
  document.querySelector('#reason-list').innerHTML = data.decision.reasons.map(x => `<li>${escapeHtml(x)}</li>`).join('');
  document.querySelector('#sessions').innerHTML = data.sessions.map((s, idx) => `
    <article class="session ${idx === 0 ? 'open' : ''}">
      <button type="button" class="session-head"><span>DAY ${String(s.day).padStart(2,'0')}</span><h3>${escapeHtml(s.title)}</h3><small>${s.minutes} min</small><b>+</b></button>
      <div class="session-body">${s.exercises.map(e => `<div><strong>${escapeHtml(e.name)}</strong><span>${e.sets} × ${escapeHtml(String(e.reps))}</span><span>${escapeHtml(e.effort)}</span><span>${escapeHtml(e.rest)}</span></div>`).join('')}</div>
    </article>`).join('');
  document.querySelectorAll('.session-head').forEach(btn => btn.addEventListener('click', () => btn.parentElement.classList.toggle('open')));
  document.querySelector('#energy-range').textContent = `${data.nutrition.energy_range[0]}–${data.nutrition.energy_range[1]}`;
  document.querySelector('#protein-range').textContent = `${data.nutrition.protein_range[0]}–${data.nutrition.protein_range[1]}`;
  document.querySelector('#diet-name').textContent = `${data.nutrition.diet} meal architecture`;
  document.querySelector('#meal-list').innerHTML = data.nutrition.meals.map((m, i) => `<div><b>0${i+1}</b><span><strong>${escapeHtml(m.name)}</strong><small>${escapeHtml(m.contents)}</small></span></div>`).join('');
  document.querySelector('#green-rule').textContent = data.adaptation.green;
  document.querySelector('#amber-rule').textContent = data.adaptation.amber;
  document.querySelector('#red-rule').textContent = data.adaptation.red;
  document.querySelector('#disclaimer').textContent = data.disclaimer;
  results.hidden = false;
  results.scrollIntoView({ behavior: 'smooth' });
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = form.querySelector('.generate');
  errorBox.textContent = '';
  button.disabled = true;
  button.querySelector('b').textContent = 'Simulating your week…';
  try {
    const response = await fetch('/api/plan', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payloadFromForm())});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not generate your plan.');
    showPlan(data);
  } catch (error) {
    errorBox.textContent = error.message;
  } finally {
    button.disabled = false;
    button.querySelector('b').textContent = 'Generate my adaptive system ↗';
  }
});
