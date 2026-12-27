// The daudcheema.com logo character in four outfits.
const INK = '#1F2E2A', SKIN = '#EFE8DA', OCHRE = '#B8741A', PINE = '#2C5A49';
const HAIR = 'M-25.2 9.2A5.9 5.9 0 0 1 -30.4 0.8A5.8 5.8 0 0 1 -32.0 -8.7A5.8 5.8 0 0 1 -29.9 -18.1A6.0 6.0 0 0 1 -24.2 -26.3A6.2 6.2 0 0 1 -15.8 -32.4A6.5 6.5 0 0 1 -5.5 -35.6A6.6 6.6 0 0 1 5.5 -35.6A6.5 6.5 0 0 1 15.8 -32.4A6.2 6.2 0 0 1 24.2 -26.3A6.0 6.0 0 0 1 29.9 -18.1A5.8 5.8 0 0 1 32.0 -8.7A5.8 5.8 0 0 1 30.4 0.8A5.9 5.9 0 0 1 25.2 9.2L20.5 1A4.3 4.3 0 0 1 13 2.5A4.6 4.6 0 0 1 5 0.5A4.6 4.6 0 0 1 -3 2.5A4.6 4.6 0 0 1 -11 0.5A5.3 5.3 0 0 1 -20.5 1.5Z';
const MOUSTACHE = 'M0 -4.5C-4 -8 -11 -8 -16 -4.5C-20.5 -1.5 -23.5 4 -24.5 10C-20 10 -16 8.5 -12 8C-7.5 7.6 -3 8 0 5.6C3 8 7.5 7.6 12 8C16 8.5 20 10 24.5 10C23.5 4 20.5 -1.5 16 -4.5C11 -8 4 -8 0 -4.5Z';
const line = (d, w = 4, c = INK) => `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}"/>`;
const shape = (d, fill, w = 4) => `<path d="${d}" fill="${fill}" stroke="${INK}" stroke-width="${w}"/>`;
const CANOPY = 'M12 37C13 13 32 3 50 3C69 3 88 14 90 37C84 32 77 32 72 36C66 30 57 30 51 34C45 30 36 30 30 36C25 32 18 32 12 37Z';
const FLIPPED = 'M12 6C20 26 34 36 51 36C68 36 82 26 90 6C84 13 77 14 71 9C66 17 57 18 51 13C45 18 36 17 31 9C25 14 18 13 12 6Z';

function head(hood) {
  return `<g transform="translate(46 66) scale(0.84)">${hood ? shape('M-27 30C-42 12 -42 -26 -20 -40C-8 -47 8 -47 20 -40C42 -26 42 12 27 30Z', hood, 4.76) : ''}
  ${shape('M-21 0C-21 23 -13 33 0 33C13 33 21 23 21 0', SKIN, 4.76)}<path d="${HAIR}" ${hood ? 'transform="translate(0 -2) scale(.82)"' : ''} fill="${INK}" stroke="${INK}" stroke-width="1.6"/>
  <circle cx="-8.5" cy="10.5" r="2.7" fill="${INK}"/><circle cx="8.5" cy="10.5" r="2.7" fill="${INK}"/><path transform="translate(0 20.5) scale(.66)" d="${MOUSTACHE}" fill="${INK}"/></g>`;
}
const legs = line('M40 109V115H35M52 109V115H57');
const shirt = (fill) => shape('M34 92C32 99 32 104 33 108H59C60 104 60 99 58 92Z', fill);
const coat = shape('M33 91C30 99 28 106 28 111H64C64 106 62 99 59 91Z', OCHRE) + line('M46 93V110', 2.6);
const calmRain = line('M5 64L2 76M14 86L11 98M4 104L1 116M94 40L91 52M84 60L81 72M97 74L94 86M88 96L85 108', 3.4);
const drizzle = line('M8 40L6 48M4 78L2 86M92 34L90 42M96 66L94 74M88 92L86 100M20 14L18 22M72 10L70 18', 3);
const storm = line('M18 20L2 32M14 52L-2 64M12 86L-3 97M98 44L83 55M100 72L86 82M96 98L82 108M60 6L45 16', 3.4);
const sun = `<circle cx="84" cy="22" r="10" fill="#E3A54A" stroke="${INK}" stroke-width="4"/>` + line('M84 3V-1M84 41V45M103 22H107M65 22H61M97 9L100 6M71 35L68 38M97 35L100 38M71 9L68 6', 3.4);

const OUTFITS = {
  nothing: sun + legs + shirt(SKIN) + line('M34 97C29 99 26 102 24 106M58 97C63 99 66 102 68 106') + head(),
  hood: drizzle + legs + shirt(PINE) + line('M34 97C29 99 27 102 27 106M58 97C63 99 65 102 65 106') + head(PINE),
  umbrella: `<g transform="translate(-1 -4.5) rotate(-20 51 34)">${line('M51 30V106')}${shape(CANOPY, OCHRE)}</g>` + calmRain + shirt(SKIN) + legs + line('M58 98C63 100 68 97 72 92') + head(),
  jacket: storm + legs + coat + line('M34 97C29 100 27 103 26 107M59 97C65 97 72 96 78 93') + `<g transform="translate(79 96) rotate(28) scale(.36) translate(-51 -104)">${line('M51 34V112', 9)}${shape(FLIPPED, '#97907F', 9)}</g>` + head(OCHRE),
};
const drawGuy = (choice) => `<svg viewBox="-8 -9 120 129" stroke-linecap="round" stroke-linejoin="round">${OUTFITS[choice]}</svg>`;
