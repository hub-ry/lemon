const gallery = document.querySelector('.thumbs');
const detail = document.querySelector('.look');
const number = n => String(n).padStart(2, '0');
gallery.innerHTML = looks.map(([name], i) =>
  `<a data-look href="#look-${i+1}" aria-label="${name}"><img src="img/look-${i+1}.jpg" alt="" loading="lazy"></a>`
).join('');

function selectLook() {
  const value = Number(location.hash.match(/^#look-(\d+)$/)?.[1]);
  const id = looks[value - 1] ? value : 1;
  const [name, pieces] = looks[id - 1];
  const total = pieces.reduce((sum, [,price]) => sum + (price ?? 0), 0);
  detail.innerHTML = `<img src="img/look-${id}.jpg" alt="Generated outfit with ${name}">
    <div><span class="number">Peak outfits &nbsp; / &nbsp; ${number(id)} of ${looks.length}</span>
    <h2>${name}</h2>
    ${pieces.map(([label,price], i) => `<div class="piece"><img src="img/look-${id}-${i+1}.jpg" alt="">
      ${label}<span class="price">${price == null ? 'Owned' : '$' + price}</span></div>`).join('')}
    <div class="total">Listed pieces<span class="price">$${total}</span></div>
    <small>Original asking prices before shipping. The mannequin is an AI preview of how the pieces might look together. Check seller measurements for fit.</small></div>`;
  [...gallery.children].forEach((a,i) => {
    if (i+1 === id) a.setAttribute('aria-current', 'true');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('hashchange', () => {
  selectLook();
  detail.focus({preventScroll:true});
  window.scrollTo(0, 0);
});
selectLook();
