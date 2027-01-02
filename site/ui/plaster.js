(() => {
  const base = new URL('../source content/backgrounds/', document.currentScript.src)
  const slug = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')

  class Plaster extends HTMLElement {
    async connectedCallback() {
      const canvas = document.createElement('canvas')
      canvas.setAttribute('aria-hidden', 'true')
      this.replaceChildren(canvas)
      const controller = this.controller = new AbortController()
      const { signal } = controller
      const offline = location.protocol === 'file:'
      const crossOrigin = Boolean(document.currentScript) && new URL(document.currentScript.src).origin !== location.origin
      const useEmbedded = (offline || crossOrigin) && Boolean(window.ryOfflineBackground)
      if (offline && !window.ryOfflineBackground) return
      try {
        const mod = useEmbedded ? null : await import(new URL('render.js', base))
        const createBackground = useEmbedded ? window.ryOfflineBackground : mod.createBackground
        if (signal.aborted) return
        const background = createBackground(canvas)
        if (!background) return
        signal.addEventListener('abort', () => background.destroy())

        let idx = 9
        const variantAttr = (this.getAttribute('variant') || '').trim().toLowerCase()
        if (variantAttr === 'ash-aperture') idx = 16
        else if (variantAttr && !useEmbedded) {
          const { variants } = await import(new URL('variants.js', base))
          const found = variants.findIndex(([name]) => slug(name) === variantAttr)
          if (found >= 0) idx = found
        }
        await background.show(idx)
        if (signal.aborted) return

        const motion = matchMedia('(prefers-reduced-motion: reduce)')
        const update = () => background.play(!motion.matches && !document.hidden)
        motion.addEventListener('change', update, { signal })
        document.addEventListener('visibilitychange', update, { signal })
        update()
      } catch (error) {
        controller.abort()
        canvas.remove()
        console.warn('Using the plain paper background', error)
      }
    }
    disconnectedCallback() { this.controller?.abort() }
  }

  if (!customElements.get('ry-plaster')) customElements.define('ry-plaster', Plaster)
})()
