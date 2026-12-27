; Eight Is a Crowd
;
; The console can draw eight sprites on a line. You are the ninth.
;
; When eight friends share your wire, the picture chip runs out of room and
; stops drawing you, and the searchlight cannot see what is not drawn. The game
; never works out whether you are hidden. It asks the chip: the chip sets its
; "sprite overflow" flag when it finds a ninth sprite, and that flag is the rule.
;
; Four more things happen while the picture is being drawn, all of them by
; changing the chip's registers at the right moment:
;
;   lines  32-160  The searchlight. Every line has its own entry in `masks`,
;                  which switches the chip between a blue tint and grey.
;   line      161  The game reads the overflow flag.
;   line      164  Sprites change from 8x16 to 8x8 pixels.
;   lines 168-231  The pond. There is no pond in memory. Each line points the
;                  chip back at a line of the picture above, from the bottom up
;                  and skipping every other one, nudged sideways for ripples.

.include "assets.inc"

PPUCTRL   = $2000
PPUMASK   = $2001
PPUSTATUS = $2002
OAMADDR   = $2003
PPUSCROLL = $2005
PPUADDR   = $2006
PPUDATA   = $2007
OAMDMA    = $4014
APUSTATUS = $4015
JOY1      = $4016
JOY2      = $4017

BUTTON_A      = $80
BUTTON_START  = $10
BUTTON_UP     = $08
BUTTON_DOWN   = $04
BUTTON_LEFT   = $02
BUTTON_RIGHT  = $01

; Interrupt each frame, background tiles from the second table.
CTRL_FIELD = %10110000          ; 8x16 sprites
CTRL_POND  = %10010000          ; 8x8 sprites

MASK_NIGHT = %10011110          ; blue tint
MASK_EDGE  = %00011110          ; plain colour
MASK_LIGHT = %00011111          ; grey: even the black sky lights up
WATER_TINT = %01000000

FRIENDS    = 24
LANES      = 8
FIELD_TOP  = 32                 ; first scanline of lane 0
SEEDS      = 9                  ; per night
NIGHTS     = 9

; The order of the sprites matters. Once the chip has found eight on a line it
; looks for a ninth with faulty arithmetic that is only right for the very next
; sprite. So the friends on your wire sit directly before you, and everything
; after you is parked off the screen.
;
;   0       the sprite whose position starts the raster code
;   1-25    reflections, in the same order as
;   26-49   the friends: those on other wires first, those on yours last
;   50      you
;   51-63   unused, all $FF
REFLECTED  = 25 * 4             ; from a reflection to its sprite
YOU        = 50 * 4

LIGHT_FROM = 32
LIGHT_TO   = 230

.enum STATE
  TITLE
  PLAY
  PAUSE                         ; caught, or between nights
  OVER
.endenum

oam     = $0200
masks   = $0300                 ; PPUMASK for each scanline
upload  = $0500                 ; address high, address low, value

; Memory survives the reset button, so the game can remember you.
keep_mark = $07F0               ; "9TH!" once the rest is valid
keep_best = $07F4

.segment "ZEROPAGE"
frames:      .res 1
blank:       .res 1             ; set when the picture ends
state:       .res 1
timer:       .res 1
pad:         .res 1
pressed:     .res 1
random:      .res 2
hidden:      .res 1             ; the chip's overflow flag, $20 or 0
fraction:    .res 1             ; thirds of a CPU cycle, for the raster code
next_mask:   .res 1
ripple:      .res 2
upload_end:  .res 1
you_x:       .res 1
you_lane:    .res 1
you_attr:    .res 1
you_hop:     .res 1
you_safe:    .res 1             ; frames before the light can catch you again
light:       .res 1             ; scanline of the light's lower edge
light_part:  .res 1
light_speed: .res 2
lives:       .res 1
night:       .res 1
seeds:       .res 1
total:       .res 1
seed_lane:   .res 1
seed_column: .res 1
seed_on:     .res 1
pips:        .res 1             ; friends shown on the scoreboard
eye:         .res 1             ; what the scoreboard's eye shows
text:        .res 2
text_at:     .res 2
text_left:   .res 1             ; characters still to print
erase_at:    .res 2
erase_left:  .res 1
fade:        .res 1             ; next entry of masks to darken, 0 when done
mates:       .res 1             ; next sprite slot for friends on your wire
others:      .res 1             ; and for all the rest
calling:     .res 1             ; friends still to look at after a call, plus one
nearest:     .res 1             ; the best so far, $FF for none
distance:    .res 1
lane_y:      .res 1
pond_y:      .res 1
t0:          .res 1
t1:          .res 1
t2:          .res 1
counts:      .res LANES         ; friends on each wire
beat:        .res 1
note:        .res 1
sound_left:  .res 1
sound_pitch: .res 2
sound_slide: .res 1
show_best:   .res 1             ; the title greets you with your best score

friend_x     = $0400
friend_part  = friend_x + FRIENDS
friend_speed = friend_part + FRIENDS
friend_lane  = friend_speed + FRIENDS
friend_attr  = friend_lane + FRIENDS   ; palette, and bit 6 when walking left
friend_hop   = friend_attr + FRIENDS

.segment "HEADER"
  .byte "NES", $1A, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0

; ----------------------------------------------------------------------------
; Raster code. A scanline lasts 113 2/3 CPU cycles, so every loop here takes 113
; cycles plus one more on two lines out of three. All branches stay in a page.
; ----------------------------------------------------------------------------
.segment "KERNEL"

.macro DELAY cycles             ; 5n + 1 cycles, uses Y
  .assert cycles .mod 5 = 1, error, "delay must be 5n + 1 cycles"
  ldy #(cycles - 1) / 5
  dey
  bne *-1
.endmacro

.macro THIRDS                   ; 12 or 13 cycles
  lda fraction
  clc
  adc #171
  sta fraction
  bcs *+2                       ; one cycle longer when taken
.endmacro

draw_field:
@clear:                         ; wait for the last frame's hit to clear
  lda blank
  bne @missed
  bit PPUSTATUS
  bvs @clear
@hit:                           ; and for sprite 0 to touch the line above
  bit PPUSTATUS
  bmi @missed
  bvc @hit
  bvs @go
@missed:                        ; the picture ended: try again on the next one
  inc blank
  rts
@go:

  DELAY 256
  DELAY 31
  lda ripple
  lda #0
  sta fraction
  ldx #FIELD_TOP
@line:
  lda masks,x
  sta PPUMASK
  THIRDS
  DELAY 86
  inx
  cpx #FIELD_TOP + LANES * 16 + 1
  bne @line

  lda PPUSTATUS                 ; every wire is drawn: was there a ninth?
  and #$20
  sta hidden
  DELAY 256
  lda #CTRL_POND                ; reflections are half as tall
  sta PPUCTRL
  DELAY 256
  DELAY 181

  ldx #0
@pond:
  ldy source_line,x
  lda masks,y
  ora #WATER_TINT
  sta next_mask
  lda #0                        ; four writes move the chip to another line
  sta PPUADDR
  sty PPUSCROLL
  THIRDS
  DELAY 41
  nop
  txa
  tay
  lda (ripple),y
  ldy source_low,x
  sta PPUSCROLL                 ; these two happen between the lines
  sty PPUADDR
  lda next_mask
  sta PPUMASK
  inx
  cpx #64
  bne @pond

  DELAY 81
  lda #$24                      ; an empty screen for the lines below
  sta PPUADDR
  lda #0
  sta PPUADDR
  lda #MASK_NIGHT
  sta PPUMASK
  rts
.assert >draw_field = >*, error, "raster code crosses a page"

; ----------------------------------------------------------------------------
.segment "CODE"

reset:
  sei
  cld
  ldx #$40
  stx JOY2
  ldx #$FF
  txs
  inx
  stx PPUCTRL
  stx PPUMASK
  stx $4010
  bit PPUSTATUS
: bit PPUSTATUS
  bpl :-
  txa                           ; clear memory, except what we keep
: sta $00,x
  sta $0100,x
  sta $0400,x
  sta $0500,x
  sta $0600,x
  inx
  bne :-
: sta $0700,x
  inx
  cpx #$F0
  bne :-

  ldx #3
: lda keep_mark,x
  cmp mark,x
  bne @cold
  dex
  bpl :-
  inc show_best
  bne @remembered
@cold:
  ldx #3
: lda mark,x
  sta keep_mark,x
  dex
  bpl :-
  lda #0
  sta keep_best
@remembered:
: bit PPUSTATUS
  bpl :-
  lda #$5A
  sta random
  lda #$0F
  sta APUSTATUS
  lda #>ripples
  sta ripple + 1
  jsr start_title

main:
  lda blank
  beq main
  lda #0
  sta blank

  ; The picture is off: copy sprites and queued background changes.
  lda #0
  sta OAMADDR
  lda #>oam
  sta OAMDMA
  ldx #0
  beq @more
@next:
  lda upload,x
  sta PPUADDR
  lda upload + 1,x
  sta PPUADDR
  lda upload + 2,x
  sta PPUDATA
  inx
  inx
  inx
@more:
  cpx upload_end
  bne @next
  jsr show
  lda #0
  sta upload_end

  jsr place_sprites             ; done before the picture reaches line 29
  jsr draw_field
  lda blank
  bne main                      ; missed it, so start over
  jsr read_pad                  ; the rest may run into the next blank
  jsr run_state
  jsr move_light
  jsr scoreboard
  jsr print
  jsr sound
  jmp main

nmi:
  inc frames
  inc blank
irq:
  rti

show:
  lda #0
  sta PPUADDR
  sta PPUADDR
  sta PPUSCROLL
  sta PPUSCROLL
  lda #CTRL_FIELD
  sta PPUCTRL
  lda #MASK_NIGHT
  sta PPUMASK
  rts

read_pad:
  lda pad
  sta t0
  lda #1
  sta JOY1
  sta pad
  lsr
  sta JOY1
: lda JOY1
  lsr
  rol pad
  bcc :-
  lda t0
  eor #$FF
  and pad
  sta pressed
  inc random + 1                ; the moment you press things is the dice
  lda pressed
  beq :+
  eor random
  adc frames
  sta random
: rts

roll:                           ; a random number in A, keeps X and Y
  lda random
  asl
  rol random + 1
  bcc :+
  eor #$2D
: sta random
  eor random + 1
  rts

; Queue one background tile: A at address t1 (high), t0 (low). Keeps Y.
queue:
  ldx upload_end
  sta upload + 2,x
  lda t1
  sta upload,x
  lda t0
  sta upload + 1,x
  inx
  inx
  inx
  stx upload_end
  rts

; ----------------------------------------------------------------------------
; Screens
; ----------------------------------------------------------------------------
load_screen:                    ; background at t0, with the picture off
  lda #0
  sta PPUCTRL
  sta PPUMASK
  sta upload_end
  sta text_left
  sta erase_left
  sta fade
  bit PPUSTATUS
  lda #$3F
  sta PPUADDR
  ldx #0
  stx PPUADDR
: lda palette,x
  sta PPUDATA
  inx
  cpx #32
  bne :-
  lda #$20
  sta PPUADDR
  ldy #0
  sty PPUADDR
  ldx #4
: lda (t0),y
  sta PPUDATA
  iny
  bne :-
  inc t1
  dex
  bne :-
  tya                           ; the second screen stays empty
  ldx #4
: sta PPUDATA
  iny
  bne :-
  dex
  bne :-

  ldx #0
: lda #$FF
  sta oam,x
  lda #MASK_NIGHT
  sta masks,x
  inx
  bne :-
  lda #13
  sta oam
  lda #0
  sta oam + 1
  lda #$20                      ; behind the line, so nobody sees it
  sta oam + 2
  lda #8
  sta oam + 3

  ldx #FRIENDS - 1
: lda friend_from,x
  sta friend_x,x
  jsr roll
  and #$3F
  adc #40
  sta friend_speed,x
  txa
  and #1
  lsr
  ror
  lsr
  sta friend_attr,x
  txa
  jsr third
  ora friend_attr,x
  sta friend_attr,x
  lda #0
  sta friend_hop,x
  dex
  bpl :-
  lda #LIGHT_FROM
  sta light
  lda #$FF
  sta pips
  sta eye
  lda #124
  sta you_x
  lda #3
  sta you_attr
  rts

third:                          ; A modulo 3
  sec
: sbc #3
  bcs :-
  adc #3
  rts

screen_on:
  lda #0
  sta blank
  lda #CTRL_FIELD
  bit PPUSTATUS
  sta PPUCTRL
: lda blank
  beq :-
  jmp show

start_title:
  lda #<title
  sta t0
  lda #>title
  sta t1
  jsr load_screen
  ldx #FRIENDS - 1
: lda title_lane,x
  sta friend_lane,x
  dex
  bpl :-
  lda #4
  sta you_lane
  lda #0
  sta light_speed + 1
  sta counts + 4
  sta timer
  lda #160
  sta light_speed

  ldx #0                        ; fixed texts
: lda title_text,x
  beq @best
  sta PPUADDR
  lda title_text + 1,x
  sta PPUADDR
  inx
  inx
@letter:
  lda title_text,x
  inx
  sec
  sbc #' '
  bcc :-
  sta PPUDATA
  bcs @letter
@best:
  lda show_best
  beq @done
  lda #$20
  sta PPUADDR
  lda #$42
  sta PPUADDR
  ldx #0
: lda back_text,x
  beq :+
  sec
  sbc #' '
  sta PPUDATA
  inx
  bne :-
: lda keep_best
  ldx #'0' - ' ' - 1
: inx
  sec
  sbc #10
  bcs :-
  stx PPUDATA
  adc #10 + '0' - ' '
  sta PPUDATA
@done:
  lda #STATE::TITLE
  sta state
  jmp screen_on

start_game:
  lda #<field
  sta t0
  lda #>field
  sta t1
  jsr load_screen
  ldx #FRIENDS - 1              ; three friends on every wire
: txa
  and #7
  sta friend_lane,x
  dex
  bpl :-
  lda #3
  sta you_lane
  sta lives
  ldx #0
  stx night
  stx seeds
  stx total
  stx seed_on
  stx you_safe
  stx you_hop

  lda #$20
  sta PPUADDR
  lda #$42
  sta PPUADDR
: lda score_text,x
  beq :+
  sec
  sbc #' '
  sta PPUDATA
  inx
  bne :-
: lda #$20
  sta PPUADDR
  lda #$42
  sta PPUADDR
  lda #TILE_HEART
  sta PPUDATA
  sta PPUDATA
  sta PPUDATA
  lda #$20
  sta PPUADDR
  lda #$50
  sta PPUADDR
  ldx #8
  lda #TILE_PIP_OFF
: sta PPUDATA
  dex
  bne :-
  stx pips
  jsr next_night
  jmp screen_on

next_night:
  inc night
  ldx night
  lda speed_low - 1,x
  sta light_speed
  lda speed_high - 1,x
  sta light_speed + 1
  lda #0
  sta seeds
  lda #LIGHT_FROM
  sta light
  lda #<$204D                   ; the night's number, on the scoreboard
  sta t0
  lda #>$204D
  sta t1
  lda night
  clc
  adc #'0' - ' '
  jsr queue
  jsr show_seeds
  ldx #<night_text
  ldy #>night_text
  lda #90
  jmp pause_with_text

show_seeds:
  lda #<$205C
  sta t0
  lda #>$205C
  sta t1
  lda seeds
  clc
  adc #'0' - ' '
  jmp queue

; Stop for A frames and print the text at X, Y.
pause_with_text:
  sta timer
  stx text
  sty text + 1
  lda #STATE::PAUSE
  sta state
  lda #FIELD_TOP
  sta fade
  ; fall through

print_text:                     ; centred on wire 3
  ldy #0
: lda (text),y
  beq :+
  iny
  bne :-
: sty text_left
  sty erase_left
  tya
  lsr
  sta t0
  lda #$50
  sec
  sbc t0
  sta text_at
  sta erase_at
  lda #$21
  sta text_at + 1
  sta erase_at + 1
  rts

; ----------------------------------------------------------------------------
; What happens in each state
; ----------------------------------------------------------------------------
run_state:
  lda state
  cmp #STATE::PLAY
  bne :+
  jmp play
: cmp #STATE::TITLE
  beq run_title
  cmp #STATE::PAUSE
  beq run_pause
  lda pressed                   ; game over
  and #BUTTON_START
  beq :+
  jmp start_title
: rts

run_title:
  lda pressed
  and #BUTTON_START
  beq :+
  jmp start_game
: inc timer
  lda timer
  and #$7F
  bne @walk
  lda you_lane                  ; join the full wire, or leave it
  eor #1
  sta you_lane
  lda #8
  sta you_hop
  ldx #<seen_text
  ldy #>seen_text
  lda you_lane
  and #1
  beq :+
  ldx #<hidden_text
  ldy #>hidden_text
: stx text
  sty text + 1
  lda #14
  sta text_left
  lda #$C9
  sta text_at
  lda #$22
  sta text_at + 1
@walk:
  lda timer
  and #1
  beq @done
  lda timer
  and #$40
  beq @right
  dec you_x
  lda #$43
  bne :+
@right:
  inc you_x
  lda #$03
: sta you_attr
@done:
  rts

run_pause:
  dec timer
  bne @done
  lda lives
  beq @over
  lda night
  cmp #NIGHTS + 1
  beq @over
  lda #STATE::PLAY
  sta state
  lda #LIGHT_FROM
  sta light
  lda #60
  sta you_safe
  lda seed_on
  bne @done
  jmp new_seed
@over:
  lda #STATE::OVER
  sta state
  sta show_best
  lda total
  cmp keep_best
  bcc @done
  sta keep_best
@done:
  rts

play:
  lda erase_left                ; take the message away
  beq :+
  lda text_left
  bne :+
  lda erase_at
  sta t0
  lda erase_at + 1
  sta t1
  jsr restore_tile
  inc erase_at
  dec erase_left
:
  lda you_safe
  beq :+
  dec you_safe
:
  lda pad                       ; walk, three pixels every two frames
  and #BUTTON_RIGHT
  beq @not_right
  lda #$03
  sta you_attr
  lda frames
  lsr
  lda you_x
  adc #1
  cmp #226
  bcs @not_right
  sta you_x
@not_right:
  lda pad
  and #BUTTON_LEFT
  beq @not_left
  lda #$43
  sta you_attr
  lda frames
  lsr
  lda you_x
  sbc #1
  cmp #24
  bcc @not_left
  sta you_x
@not_left:
  lda pressed
  and #BUTTON_UP
  beq :+
  lda you_lane
  beq :+
  ldy you_lane
  dey
  jsr hop
: lda pressed
  and #BUTTON_DOWN
  beq :+
  ldy you_lane
  cpy #LANES - 1
  beq :+
  iny
  jsr hop
: lda pressed
  bpl :+                        ; A
  jsr call_friend
: jsr find_friend
  lda frames                    ; now and then a friend wanders off
  and #$1F
  bne :+
  jsr wander
:
  lda seed_on
  beq @done
  lda seed_lane
  cmp you_lane
  bne @done
  lda seed_column
  asl
  asl
  asl
  sec
  sbc you_x
  clc
  adc #10
  cmp #21
  bcs @done
  jmp take_seed
@done:
  rts

hop:                            ; to wire Y
  sty t0
  ldx you_lane
  lda counts,x                  ; only your own wire can hold eight friends
  cmp #8
  bcc @go
  ldx #FRIENDS - 1              ; so one of them comes along
: lda friend_lane,x
  cmp you_lane
  beq :+
  dex
  bpl :-
: lda t0
  sta friend_lane,x
  lda #8
  sta friend_hop,x
  ldx you_lane
  dec counts,x
  ldx t0
  inc counts,x
@go:
  lda t0
  sta you_lane
  lda #8
  sta you_hop
  lda #$40
  ldx #$01
  ldy #<-6
  bne start_sound

; Bring the nearest friend one wire closer. The search looks at eight friends
; per frame, because there is little time between two pictures.
call_friend:
  ldx you_lane
  lda counts,x
  cmp #8
  bcs @done
  lda calling
  bne @done                     ; still busy with the last call
  lda #FRIENDS
  sta calling
  lda #$FF
  sta distance
  sta nearest
@done:
  rts

find_friend:
  ldx calling
  beq @done
  ldy #FRIENDS / 3
@each:
  lda friend_lane - 1,x
  sec
  sbc you_lane
  beq @skip
  bcs :+
  eor #$FF
  adc #1
: asl                           ; a wire counts as 32 pixels
  asl
  asl
  asl
  asl
  sta t1
  lda friend_x - 1,x
  sec
  sbc you_x
  bcs :+
  eor #$FF
  adc #1
: lsr
  lsr
  clc
  adc t1
  bcs @skip
  cmp distance
  bcs @skip
  sta distance
  stx nearest
@skip:
  dex
  dey
  bne @each
  stx calling
  txa
  bne @done
  ldx nearest
  bmi @done
  dex
  ldy friend_lane,x
  cpy you_lane
  beq @done
  bcc :+
  dey
  dey
: iny
  jsr move_friend
  lda #$A0
  ldx #$00
  ldy #<-4
  bne start_sound
@done:
  rts

start_sound:                    ; pitch X:A, sliding by Y each frame
  sta sound_pitch
  stx sound_pitch + 1
  sty sound_slide
  lda #10
  sta sound_left
  rts

move_friend:                    ; friend X to wire Y, if there is room
  lda counts,y
  cpy you_lane
  bne :+
  cmp #8
  bcc @go
  rts
: cmp #7                        ; other wires stop at seven
  bcs @done
@go:
  sty t0
  ldy friend_lane,x             ; keep the counts right within the frame
  lda counts,y
  sbc #0                        ; carry is clear: one less
  sta counts,y
  ldy t0
  lda counts,y
  adc #0                        ; carry is set: one more
  sta counts,y
  tya
  sta friend_lane,x
  lda #8
  sta friend_hop,x
@done:
  rts

wander:
  jsr roll
  and #$1F
  cmp #FRIENDS
  bcs @done
  tax
  ldy friend_lane,x
  cpy you_lane                  ; but not away from you
  beq @done
  jsr roll
  bmi @up
  iny
  cpy #LANES
  bcc move_friend
  rts
@up:
  dey
  bpl move_friend
@done:
  rts

new_seed:
: jsr roll
  and #7
  cmp you_lane
  beq :-
  sta seed_lane
  jsr roll
  and #$0F
  adc #6
  sta seed_column
  lda #1
  sta seed_on
  jsr seed_address
  lda #TILE_SEED
  jmp queue

seed_address:                   ; $20A0 + lane * 64 + column
  lda #0
  sta t1
  lda seed_lane
  lsr
  ror t1
  lsr
  ror t1
  pha
  lda t1
  clc
  adc #$A0
  sta t0
  pla
  adc #$20
  sta t1
  lda t0
  ora seed_column
  sta t0
  rts

restore_tile:                   ; put back what the screen had at t1:t0
  lda t1
  pha
  sec
  sbc #$20
  clc
  adc #>field
  sta t1
  ldy t0
  lda #<field
  sta t0
  lda (t0),y
  sty t0
  tax
  pla
  sta t1
  txa
  jmp queue
.assert <field = 0, error, "field must start a page"

take_seed:
  lda #0
  sta seed_on
  jsr seed_address
  jsr restore_tile
  inc total
  inc seeds
  lda #$60
  ldx #$00
  ldy #<-3
  jsr start_sound
  lda seeds
  cmp #SEEDS
  beq :+
  jsr show_seeds
  jmp new_seed
: lda night
  cmp #NIGHTS
  beq :+
  jmp next_night
: inc night                     ; the last night is over
  jsr show_seeds
  ldx #<morning_text
  ldy #>morning_text
  lda #120
  jmp pause_with_text

; ----------------------------------------------------------------------------
; Move the friends and write everybody's sprites, in the order explained above.
; ----------------------------------------------------------------------------
place_sprites:
  lda frames
  lsr
  lsr
  and #31
  sta ripple
  lda #0
  ldx #LANES - 1
: sta counts,x
  dex
  bpl :-
  sta others
  lda #REFLECTED
  sta mates

  ldx #FRIENDS - 1
@each:
  lda friend_part,x
  clc
  adc friend_speed,x
  sta friend_part,x
  bcc @moved
  lda friend_attr,x
  and #$40
  bne @left
  inc friend_x,x
  lda friend_x,x
  cmp #226
  bcs @turn
  bcc @moved
@left:
  dec friend_x,x
  lda friend_x,x
  cmp #24
  bcs @moved
@turn:
  lda friend_attr,x
  eor #$40
  sta friend_attr,x
@moved:
  ldy friend_lane,x
  lda counts,y
  clc
  adc #1
  sta counts,y
  lda sprite_y,y
  sta lane_y
  lda mirror_y,y
  sta pond_y
  cpy you_lane
  bne @other
  lda mates
  sec
  sbc #4
  sta mates
  bne @write
@other:
  lda others
  clc
  adc #4
  sta others
@write:
  tay
  lda lane_y
  sta oam + REFLECTED,y
  lda pond_y
  sta oam,y
  lda friend_hop,x
  beq @standing
  dec friend_hop,x
  lda #6
  bne @tile
@standing:
  lda friend_x,x
  and #4
  lsr
  adc #2
@tile:
  sta oam + REFLECTED + 1,y
  lda #14
  sta oam + 1,y
  lda friend_attr,x
  sta oam + REFLECTED + 2,y
  sta oam + 2,y
  lda friend_x,x
  sta oam + REFLECTED + 3,y
  sta oam + 3,y
  dex
  bmi :+
  jmp @each

: ldy you_lane
  lda sprite_y,y
  sta oam + YOU
  lda mirror_y,y
  sta oam + YOU - REFLECTED
  lda you_hop
  beq :+
  dec you_hop
  lda #12
  bne @you
: lda you_x
  and #4
  lsr
  adc #8
@you:
  sta oam + YOU + 1
  lda #15
  sta oam + YOU - REFLECTED + 1
  lda you_safe                  ; blink while the light cannot catch you
  and #4
  beq :+
  lda #$FC
: eor #$FF
  and you_attr
  sta oam + YOU + 2
  sta oam + YOU - REFLECTED + 2
  lda you_x
  sta oam + YOU + 3
  sta oam + YOU - REFLECTED + 3
  rts

; ----------------------------------------------------------------------------
; The light, and the rule
; ----------------------------------------------------------------------------
move_light:
  lda fade                      ; after a pause, darkness returns from the top
  beq @no_fade
  tax
  lda #MASK_NIGHT
  sta masks,x
  sta masks + 1,x
  sta masks + 2,x
  inx
  inx
  inx
  cpx #FIELD_TOP + LANES * 16 + 1
  bcc :+
  ldx #0
: stx fade
@no_fade:
  lda state
  cmp #STATE::PAUSE
  beq @done
  lda light_part
  clc
  adc light_speed
  sta light_part
  lda light_speed + 1
  adc #0
  beq @check
  tay
@step:
  ldx light
  lda #MASK_EDGE
  sta masks,x
  sta masks - 27,x
  lda #MASK_LIGHT
  sta masks - 3,x
  lda #MASK_NIGHT
  sta masks - 30,x
  inx
  cpx #LIGHT_TO
  bcc :+
  ldx #LIGHT_FROM
: stx light
  dey
  bne @step
@check:
  lda state
  cmp #STATE::PLAY
  bne @done
  lda you_safe
  bne @done
  ldx you_lane
  lda light
  sec
  sbc sprite_y,x
  cmp #12                       ; does the light touch you?
  bcc @done
  cmp #40
  bcs @done
  lda hidden                    ; and did the chip draw you?
  bne @done
  dec lives
  lda #$20
  sta t1
  lda lives
  clc
  adc #$42
  sta t0
  lda #0
  jsr queue
  lda #$80
  ldx #$01
  ldy #12
  jsr start_sound
  ldx #<caught_text
  ldy #>caught_text
  lda lives
  bne :+
  ldx #<over_text
  ldy #>over_text
: lda #80
  jmp pause_with_text
@done:
  rts

; ----------------------------------------------------------------------------
; Scoreboard and texts: at most three background tiles per frame
; ----------------------------------------------------------------------------
scoreboard:
  lda state
  cmp #STATE::TITLE
  beq @done
  ldx you_lane                  ; one dot per friend on your wire
  lda #$20
  sta t1
  lda pips
  cmp counts,x
  beq @eye
  bcs @fewer
  inc pips
  adc #$50
  sta t0
  lda #TILE_PIP_ON
  bne @pip
@fewer:
  dec pips
  adc #$50 - 2
  sta t0
  lda #TILE_PIP_OFF
@pip:
  jsr queue
@eye:
  lda hidden
  cmp eye
  beq @done
  sta eye
  ldy #TILE_EYE_OPEN
  cmp #0
  beq :+
  ldy #TILE_EYE_SHUT
: lda #$59
  sta t0
  tya
  jsr queue
  inc t0
  iny
  tya
  jmp queue
@done:
  rts

print:
  lda text_left
  beq @done
  dec text_left
  ldy #0
  lda (text),y
  sec
  sbc #' '
  tay
  inc text
  bne :+
  inc text + 1
: lda text_at
  sta t0
  inc text_at
  lda text_at + 1
  sta t1
  tya
  jmp queue
@done:
  rts

; ----------------------------------------------------------------------------
; Sound. The crowd plays the music: each wire is a note, and the tune steps
; through the wires, so it changes as friends move. The low pulse is the light
; coming closer.
; ----------------------------------------------------------------------------
sound:
  lda sound_left
  beq @quiet
  dec sound_left
  ora #$B0
  sta $4000
  lda #$08
  sta $4001
  lda sound_pitch
  sta $4002
  lda sound_pitch + 1
  sta $4003
  ldx #0
  lda sound_slide
  bpl :+
  dex
: clc
  adc sound_pitch
  sta sound_pitch
  txa
  adc sound_pitch + 1
  sta sound_pitch + 1
  bpl @music
@quiet:
  lda #$30
  sta $4000
@music:
  dec beat
  bpl @radar
  lda #11
  sta beat
  ldx note
  inx
  txa
  and #LANES - 1
  sta note
  tax
  lda counts,x
  beq @radar
  cmp #6
  bcc :+
  lda #6
: ora #$80                      ; more friends, longer note
  sta $4004
  lda #$08
  sta $4005
  lda note_low,x
  sta $4006
  lda note_high,x
  sta $4007
@radar:
  lda state
  cmp #STATE::PLAY
  bne @silent
  ldx you_lane
  lda sprite_y,x
  clc
  adc #12
  sec
  sbc light
  bcc @silent
  cmp #64
  bcs @silent
  lsr
  lsr
  sta t0                        ; quicker as it approaches
  lda frames
  and #$0F
  cmp t0
  bcc @silent
  lda #$FF
  sta $4008
  lda #$80
  sta $400A
  lda #$01
  sta $400B
  rts
@silent:
  lda #$80
  sta $4008
  sta $400B
  rts

; ----------------------------------------------------------------------------
.segment "RODATA"
.align 256
title: .incbin "title.nam"
field: .incbin "field.nam"

ripples:                        ; sideways shift, 32 lines per wave
.repeat 3
  .byte 2,2,3,3,3,4,4,4,4,4,4,4,3,3,3,2,2,2,1,1,1,0,0,0,0,0,0,0,1,1,1,2
.endrepeat
.assert <ripples = 0, error, "ripples must start a page"

source_line:                    ; the scanline each line of the pond shows
.repeat 64, i
  .byte 159 - 2 * i
.endrepeat
source_low:                     ; and the low half of its address
.repeat 64, i
  .byte .lobyte(((159 - 2 * i) / 8) * 32)
.endrepeat
.assert >source_line = >(* - 1), error, "pond tables cross a page"

sprite_y:                       ; sprites appear one line below their position
.repeat LANES, i
  .byte FIELD_TOP + i * 16 - 1
.endrepeat
mirror_y:
.repeat LANES, i
  .byte 223 - i * 8
.endrepeat

palette:
  .byte $0F,$01,$12,$28, $0F,$38,$12,$28, $0F,$16,$00,$30, $0F,$0B,$1B,$2B
  .byte $0F,$16,$2A,$30, $0F,$21,$2A,$30, $0F,$24,$2A,$30, $0F,$30,$28,$0F

friend_from:
.repeat FRIENDS, i
  .byte 28 + (i * 77) .mod 192
.endrepeat
title_lane:                     ; eight on wire 5
  .byte 5,5,5,5,5,5,5,5, 3,3,3,4,4,4, 6,6,6,6,6, 7,7,7,7,7

speed_low:  .byte 128, 154, 180, 205, 230, 0, 26, 64, 102
speed_high: .byte 0, 0, 0, 0, 0, 1, 1, 1, 1

note_low:                       ; five notes to the octave, high wires sing high
  .byte $BD, $D4, $FD, $1C, $52, $7C, $AA, $FC
note_high:
  .byte 0, 0, 0, 1, 1, 1, 1, 1

mark: .byte "9TH!"

title_text:
  .byte $21, $24, "YOU ARE THE NINTH SPRITE", 1
  .byte $21, $6A, "PRESS START", 1
  .byte 0
back_text:    .byte "WELCOME BACK.  YOUR BEST: ", 0
seen_text:    .byte "NOW YOU SEE ME"
hidden_text:  .byte "NOW YOU DON'T "
score_text:   .byte "     NIGHT                0/9", 0
night_text:   .byte "FIND NINE SEEDS", 0
caught_text:  .byte "SEEN!", 0
over_text:    .byte "GAME OVER", 0
morning_text: .byte "GOOD MORNING", 0

.segment "VECTORS"
  .word nmi, reset, irq

.segment "CHR"
  .incbin "tiles.chr"
