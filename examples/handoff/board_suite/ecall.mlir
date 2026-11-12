module {
  %s0 = "atlas.start"() : () -> !atlas.state
  %s1 = "atlas.trap"(%s0) {kind = "ecall"} : (!atlas.state) -> !atlas.state
}
