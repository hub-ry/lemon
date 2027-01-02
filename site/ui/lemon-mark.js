(() => {
  class Lemon extends HTMLElement {
    connectedCallback() {
      this.setAttribute('aria-hidden', 'true')
      this.innerHTML = `<svg viewBox="0 0 56 47" fill="none" stroke="#252316" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <path d="M31 16Q28 3 13 4Q17 16 31 16Z" fill="#75a44b"/>
        <path d="M30 16Q31 6 44 3Q42 14 30 16Z" fill="#4e843a"/>
        <path d="M6 28C11 15 24 11 37 14C44 16 47 13 49 17Q49 20 50 22C56 34 36 47 19 43Q12 42 8 39C-1 39 3 33 6 28Z" fill="#ffdf32"/>
        <path d="M11 27Q13 23 18 21" stroke="#fff9c0" stroke-width="3"/>
        <path d="M24 28v2" stroke-width="3"/>
        <path class="eye" d="M37 26v2" stroke-width="3"/>
        <path class="smile" d="M28 32q3 4 6-1"/>
        <circle class="o" cx="31" cy="32" r="1.8" fill="#252316"/>
        <path d="M18 33h3m19-3h3" stroke="#ee9061" stroke-width="2.6"/>
      </svg>`
    }
  }
  if (!customElements.get('lemon-mark')) customElements.define('lemon-mark', Lemon)
})()
