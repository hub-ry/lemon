const theme = document.querySelector('#theme');
const system = matchMedia('(prefers-color-scheme: dark)');
try { theme.value = localStorage.getItem('theme') || 'system'; } catch {}
function updateTheme() {
  const dark = theme.value === 'dark' || (theme.value === 'system' && system.matches);
  document.body.className = dark ? 'ry-dark' : 'ry-light';
  const texture = document.createElement('ry-plaster');
  texture.setAttribute('variant', dark ? 'midnight-photocopy' : 'raking-plaster');
  document.querySelector('ry-plaster').replaceWith(texture);
}
system.addEventListener('change', updateTheme);
theme.addEventListener('change', () => {
  updateTheme();
  try { localStorage.setItem('theme', theme.value); } catch {}
});
updateTheme();
